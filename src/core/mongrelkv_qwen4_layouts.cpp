// src/core/mongrelkv_qwen4_layouts.cpp - Qwen4 MHSP layout converters: direct QSA F16 paged scatter,
// wire->F16/INT8 QSA pack, cache-blocked parallel GDN state/conv & PLE conv transposes, and QSA dead indexer key.
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_parallel.hpp"
#include "mongrelkv_layouts_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::core {
namespace {

using detail::f16_to_f32_finite_inline;
using detail::f32_to_f16_finite_row;
using detail::f32_to_f16_finite_scalar;
using detail::read_u16_le;
using detail::u8_to_i8;

inline bool decode_hybrid_kv_row_to_f32(const uint8_t* wire, uint8_t wire_kv_type, size_t row_idx, int64_t hd,
                                        float* out, std::string& err) {
    if (wire_kv_type == MK_HYBRID_KV_F16) {
        const uint8_t* p = wire + row_idx * static_cast<size_t>(hd) * 2u;
        for (int64_t d = 0; d < hd; ++d) {
            if (!f16_to_f32_finite_inline(read_u16_le(p + static_cast<size_t>(d) * 2u), out[d])) {
                err = "mongrelkv: non-finite FP16 value in MHSP QSA KV";
                return false;
            }
        }
        return true;
    }
    if (wire_kv_type == MK_HYBRID_KV_Q8_0) {
        const size_t blocks_per_row = static_cast<size_t>(hd) / 32u;
        const uint8_t* p = wire + row_idx * blocks_per_row * 34u;
        for (size_t b = 0u; b < blocks_per_row; ++b) {
            float scale = 0.0f;
            if (!f16_to_f32_finite_inline(read_u16_le(p + b * 34u), scale)) {
                err = "mongrelkv: non-finite FP16 scale in MHSP Q8_0 KV";
                return false;
            }
            const uint8_t* qs = p + b * 34u + 2u;
            float* dst = out + b * 32u;
            for (size_t j = 0u; j < 32u; ++j) {
                const float v = static_cast<float>(u8_to_i8(qs[j])) * scale;
                if (!std::isfinite(v)) {
                    err = "mongrelkv: non-finite dequantized MHSP Q8_0 KV element";
                    return false;
                }
                dst[j] = v;
            }
        }
        return true;
    }
    err = "mongrelkv: unsupported MHSP wire KV type";
    return false;
}

inline bool quant_qsa_row_q8(const float* src, int64_t hd, int64_t q8_group, int8_t* dq, uint16_t* ds) {
    const int64_t ng = hd / q8_group;
    for (int64_t grp = 0; grp < ng; ++grp) {
        const float* x = src + grp * q8_group;
        float amax = 0.0f;
        for (int64_t i = 0; i < q8_group; ++i) {
            if (!std::isfinite(x[i])) return false;
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float raw_s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        uint16_t sb = 0u;
        if (!f32_to_f16_finite_scalar(raw_s, sb)) return false;
        float seff = 0.0f;
        if (!f16_to_f32_finite_inline(sb, seff)) return false;
        if (amax > 0.0f && seff == 0.0f) {
            sb = 0x0001u;
            (void) f16_to_f32_finite_inline(sb, seff);
        }
        ds[grp] = sb;
        int8_t* out_q = dq + grp * q8_group;
        for (int64_t i = 0; i < q8_group; ++i) {
            int q = seff > 0.0f ? static_cast<int>(std::nearbyintf(x[i] / seff)) : 0;
            q = std::clamp(q, -127, 127);
            out_q[i] = static_cast<int8_t>(q);
        }
    }
    return true;
}

}  // namespace

bool mongrelkv_scatter_qsa_f16_paged(const uint8_t* k_wire, size_t k_wire_len,
                                     const uint8_t* v_wire, size_t v_wire_len,
                                     int64_t n_pos, int64_t nh, int64_t hd, int64_t page_size,
                                     uint16_t* k_paged, uint16_t* v_paged, std::string& err) {
    if (!k_wire || !v_wire || !k_paged || !v_paged || n_pos <= 0 || nh <= 0 || hd <= 0 || page_size <= 0) {
        err = "mongrelkv: invalid QSA F16 paged scatter arguments";
        return false;
    }
    const size_t total_wire_bytes = static_cast<size_t>(n_pos) * static_cast<size_t>(nh) *
                                    static_cast<size_t>(hd) * sizeof(uint16_t);
    if (k_wire_len != total_wire_bytes || v_wire_len != total_wire_bytes) {
        err = "mongrelkv: QSA F16 wire byte length mismatch";
        return false;
    }
    const size_t n_pages = static_cast<size_t>((n_pos + page_size - 1) / page_size);
    const size_t work_elems = static_cast<size_t>(n_pos) * static_cast<size_t>(nh) * static_cast<size_t>(hd);
    const size_t max_thr = work_elems >= 65536u ? 0u : 1u;

    return mongrelkv_parallel_for(
        n_pages, max_thr,
        [&](size_t pg, std::string& lerr) -> bool {
            const int64_t t0 = static_cast<int64_t>(pg) * page_size;
            const int64_t t_end = std::min<int64_t>(t0 + page_size, n_pos);
            for (int64_t t = t0; t < t_end; ++t) {
                const int64_t in_pg = t - t0;
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t src_byte_off =
                        (static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(h)) *
                        static_cast<size_t>(hd) * 2u;
                    const size_t dst_off =
                        ((pg * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(page_size) +
                         static_cast<size_t>(in_pg)) *
                        static_cast<size_t>(hd);
                    const uint8_t* sk = k_wire + src_byte_off;
                    const uint8_t* sv = v_wire + src_byte_off;
                    uint16_t* dk = k_paged + dst_off;
                    uint16_t* dv = v_paged + dst_off;
                    uint32_t bad = 0u;
                    for (int64_t d = 0; d < hd; ++d) {
                        const uint16_t kb = read_u16_le(sk + static_cast<size_t>(d) * 2u);
                        const uint16_t vb = read_u16_le(sv + static_cast<size_t>(d) * 2u);
                        bad |= static_cast<uint32_t>((kb & 0x7C00u) == 0x7C00u) |
                               static_cast<uint32_t>((vb & 0x7C00u) == 0x7C00u);
                        dk[d] = kb;
                        dv[d] = vb;
                    }
                    if (bad != 0u) {
                        lerr = "mongrelkv: non-finite FP16 value in MHSP QSA KV";
                        return false;
                    }
                }
            }
            const int64_t rem = (t0 + page_size) - t_end;
            if (rem > 0) {
                const int64_t in_pg0 = t_end - t0;
                const size_t zero_bytes = static_cast<size_t>(rem) * static_cast<size_t>(hd) * sizeof(uint16_t);
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t dst_off =
                        ((pg * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(page_size) +
                         static_cast<size_t>(in_pg0)) *
                        static_cast<size_t>(hd);
                    std::memset(k_paged + dst_off, 0, zero_bytes);
                    std::memset(v_paged + dst_off, 0, zero_bytes);
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_pack_qsa_kv_from_wire(const uint8_t* k_wire, size_t k_wire_len,
                                     const uint8_t* v_wire, size_t v_wire_len,
                                     uint8_t wire_kv_type, bool dst_int8,
                                     int64_t n_pos, int64_t nh, int64_t hd, int64_t page_size, int64_t q8_group,
                                     uint8_t* k_out, uint8_t* v_out, uint16_t* ks_out, uint16_t* vs_out,
                                     std::string& err) {
    if (!k_wire || !v_wire || !k_out || !v_out || n_pos <= 0 || nh <= 0 || hd <= 0 || page_size <= 0) {
        err = "mongrelkv: invalid QSA wire pack arguments";
        return false;
    }
    if (wire_kv_type == MK_HYBRID_KV_F16 && !dst_int8) {
        return mongrelkv_scatter_qsa_f16_paged(k_wire, k_wire_len, v_wire, v_wire_len, n_pos, nh, hd, page_size,
                                               reinterpret_cast<uint16_t*>(k_out), reinterpret_cast<uint16_t*>(v_out),
                                               err);
    }
    size_t exp_wire = 0u;
    const uint64_t n_elems = static_cast<uint64_t>(n_pos) * static_cast<uint64_t>(nh) * static_cast<uint64_t>(hd);
    if (wire_kv_type == MK_HYBRID_KV_F16) {
        exp_wire = static_cast<size_t>(n_elems * 2u);
    } else if (wire_kv_type == MK_HYBRID_KV_Q8_0) {
        if ((hd % 32) != 0) {
            err = "mongrelkv: MHSP Q8_0 head_dim must be divisible by 32";
            return false;
        }
        exp_wire = static_cast<size_t>((n_elems / 32u) * 34u);
    } else {
        err = "mongrelkv: unsupported MHSP wire KV type";
        return false;
    }
    if (k_wire_len != exp_wire || v_wire_len != exp_wire) {
        err = "mongrelkv: MHSP QSA KV wire byte length mismatch";
        return false;
    }
    if (dst_int8) {
        if (q8_group <= 0 || (hd % q8_group) != 0 || !ks_out || !vs_out) {
            err = "mongrelkv: QSA head_dim not divisible by KV_Q8_GROUP or missing scale buffers";
            return false;
        }
    }
    const size_t n_pages = static_cast<size_t>((n_pos + page_size - 1) / page_size);
    const size_t work_elems = static_cast<size_t>(n_pos) * static_cast<size_t>(nh) * static_cast<size_t>(hd);
    const size_t max_thr = work_elems >= 65536u ? 0u : 1u;
    const int64_t ng = dst_int8 ? (hd / q8_group) : 0;

    return mongrelkv_parallel_for(
        n_pages, max_thr,
        [&](size_t pg, std::string& lerr) -> bool {
            std::vector<float> row_k(static_cast<size_t>(hd));
            std::vector<float> row_v(static_cast<size_t>(hd));
            const int64_t t0 = static_cast<int64_t>(pg) * page_size;
            const int64_t t_end = std::min<int64_t>(t0 + page_size, n_pos);
            for (int64_t t = t0; t < t_end; ++t) {
                const int64_t in_pg = t - t0;
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t row_idx = static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(h);
                    const size_t base_cell =
                        (pg * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(page_size) +
                        static_cast<size_t>(in_pg);
                    if (!decode_hybrid_kv_row_to_f32(k_wire, wire_kv_type, row_idx, hd, row_k.data(), lerr) ||
                        !decode_hybrid_kv_row_to_f32(v_wire, wire_kv_type, row_idx, hd, row_v.data(), lerr)) {
                        return false;
                    }
                    if (!dst_int8) {
                        auto* k16 = reinterpret_cast<uint16_t*>(k_out) + base_cell * static_cast<size_t>(hd);
                        auto* v16 = reinterpret_cast<uint16_t*>(v_out) + base_cell * static_cast<size_t>(hd);
                        if (!f32_to_f16_finite_row(row_k.data(), static_cast<int>(hd), k16) ||
                            !f32_to_f16_finite_row(row_v.data(), static_cast<int>(hd), v16)) {
                            lerr = "mongrelkv: non-finite or overflowing FP16 value in MHSP QSA KV";
                            return false;
                        }
                    } else {
                        auto* kq = reinterpret_cast<int8_t*>(k_out) + base_cell * static_cast<size_t>(hd);
                        auto* vq = reinterpret_cast<int8_t*>(v_out) + base_cell * static_cast<size_t>(hd);
                        uint16_t* ks = ks_out + base_cell * static_cast<size_t>(ng);
                        uint16_t* vs = vs_out + base_cell * static_cast<size_t>(ng);
                        if (!quant_qsa_row_q8(row_k.data(), hd, q8_group, kq, ks) ||
                            !quant_qsa_row_q8(row_v.data(), hd, q8_group, vq, vs)) {
                            lerr = "mongrelkv: non-finite value quantizing MHSP QSA KV to int8";
                            return false;
                        }
                    }
                }
            }
            const int64_t rem = (t0 + page_size) - t_end;
            if (rem > 0) {
                const int64_t in_pg0 = t_end - t0;
                for (int64_t h = 0; h < nh; ++h) {
                    const size_t base_cell =
                        (pg * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(page_size) +
                        static_cast<size_t>(in_pg0);
                    if (!dst_int8) {
                        const size_t zbytes = static_cast<size_t>(rem) * static_cast<size_t>(hd) * sizeof(uint16_t);
                        std::memset(reinterpret_cast<uint16_t*>(k_out) + base_cell * static_cast<size_t>(hd), 0, zbytes);
                        std::memset(reinterpret_cast<uint16_t*>(v_out) + base_cell * static_cast<size_t>(hd), 0, zbytes);
                    } else {
                        const size_t qbytes = static_cast<size_t>(rem) * static_cast<size_t>(hd);
                        const size_t sbytes = static_cast<size_t>(rem) * static_cast<size_t>(ng) * sizeof(uint16_t);
                        std::memset(k_out + base_cell * static_cast<size_t>(hd), 0, qbytes);
                        std::memset(v_out + base_cell * static_cast<size_t>(hd), 0, qbytes);
                        std::memset(ks_out + base_cell * static_cast<size_t>(ng), 0, sbytes);
                        std::memset(vs_out + base_cell * static_cast<size_t>(ng), 0, sbytes);
                    }
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_mhsp_gdn_state_to_basalt(const float* src_nv_dv_dk, size_t nk, size_t nv, size_t dv, size_t dk,
                                        float* dst_dk_nv_dv, std::string& err) {
    if (!src_nv_dv_dk || !dst_dk_nv_dv || nk == 0u || nv == 0u || dv == 0u || dk == 0u || (nv % nk) != 0u) {
        err = "mongrelkv: invalid GDN state dimensions for HF->GGUF [NV,DV,DK]->[DK,NV,DV] conversion";
        return false;
    }
    const size_t rep = nv / nk;
    const size_t total = nv * dv * dk;
    const size_t max_thr = total >= (256u * 1024u) ? 0u : 1u;
    constexpr size_t kTile = 16u;

    return mongrelkv_parallel_for(
        nv, max_thr,
        [&](size_t hf_h, std::string& lerr) -> bool {
            const size_t qh = hf_h / rep;
            const size_t r = hf_h % rep;
            const size_t gguf_h = r * nk + qh;
            const float* head_src = src_nv_dv_dk + hf_h * dv * dk;
            alignas(64) float tile[kTile][kTile];
            for (size_t j0 = 0u; j0 < dv; j0 += kTile) {
                const size_t jn = std::min(kTile, dv - j0);
                for (size_t i0 = 0u; i0 < dk; i0 += kTile) {
                    const size_t in = std::min(kTile, dk - i0);
                    for (size_t dj = 0u; dj < jn; ++dj) {
                        const float* srow = head_src + (j0 + dj) * dk + i0;
                        for (size_t di = 0u; di < in; ++di) {
                            const float v = srow[di];
                            if (!std::isfinite(v)) {
                                lerr = "mongrelkv: non-finite GDN state element";
                                return false;
                            }
                            tile[di][dj] = v;
                        }
                    }
                    for (size_t di = 0u; di < in; ++di) {
                        float* drow = dst_dk_nv_dv + ((i0 + di) * nv + gguf_h) * dv + j0;
                        std::memcpy(drow, tile[di], jn * sizeof(float));
                    }
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_basalt_gdn_state_to_canonical(const float* src_dk_nv_dv, size_t nk, size_t nv, size_t dv, size_t dk,
                                             float* dst_nv_dv_dk, std::string& err) {
    if (!src_dk_nv_dv || !dst_nv_dv_dk || nk == 0u || nv == 0u || dv == 0u || dk == 0u || (nv % nk) != 0u) {
        err = "mongrelkv: invalid GDN state dimensions for GGUF->HF [DK,NV,DV]->[NV,DV,DK] conversion";
        return false;
    }
    const size_t rep = nv / nk;
    const size_t total = nv * dv * dk;
    const size_t max_thr = total >= (256u * 1024u) ? 0u : 1u;
    constexpr size_t kTile = 16u;

    return mongrelkv_parallel_for(
        nv, max_thr,
        [&](size_t hf_h, std::string& lerr) -> bool {
            const size_t qh = hf_h / rep;
            const size_t r = hf_h % rep;
            const size_t gguf_h = r * nk + qh;
            float* head_dst = dst_nv_dv_dk + hf_h * dv * dk;
            alignas(64) float tile[kTile][kTile];
            for (size_t i0 = 0u; i0 < dk; i0 += kTile) {
                const size_t in = std::min(kTile, dk - i0);
                for (size_t j0 = 0u; j0 < dv; j0 += kTile) {
                    const size_t jn = std::min(kTile, dv - j0);
                    for (size_t di = 0u; di < in; ++di) {
                        const float* srow = src_dk_nv_dv + ((i0 + di) * nv + gguf_h) * dv + j0;
                        for (size_t dj = 0u; dj < jn; ++dj) {
                            const float v = srow[dj];
                            if (!std::isfinite(v)) {
                                lerr = "mongrelkv: non-finite GDN state element";
                                return false;
                            }
                            tile[dj][di] = v;
                        }
                    }
                    for (size_t dj = 0u; dj < jn; ++dj) {
                        std::memcpy(head_dst + (j0 + dj) * dk + i0, tile[dj], in * sizeof(float));
                    }
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_mhsp_gdn_conv_to_basalt(const float* src_taps_ch, size_t dconv_m1, size_t nk, size_t dk,
                                       size_t nv, size_t dv, float* dst_ch_taps, std::string& err) {
    if (!src_taps_ch || !dst_ch_taps || dconv_m1 == 0u || nk == 0u || dk == 0u || nv == 0u || dv == 0u ||
        (nv % nk) != 0u) {
        err = "mongrelkv: invalid GDN conv_state dimensions for HF->GGUF [dconv-1,C]->[C,dconv-1] conversion";
        return false;
    }
    const size_t qk_dim = 2u * nk * dk;
    const size_t v_dim = nv * dv;
    const size_t c_total = qk_dim + v_dim;
    const size_t rep = nv / nk;
    const size_t total = dconv_m1 * c_total;

    auto run_qk = [&](size_t c0, size_t c1, std::string& lerr) -> bool {
        for (size_t c = c0; c < c1; ++c) {
            float* drow = dst_ch_taps + c * dconv_m1;
            for (size_t tap = 0u; tap < dconv_m1; ++tap) {
                const float val = src_taps_ch[tap * c_total + c];
                if (!std::isfinite(val)) {
                    lerr = "mongrelkv: non-finite GDN conv_state Q/K element";
                    return false;
                }
                drow[tap] = val;
            }
        }
        return true;
    };

    auto run_v_head = [&](size_t hf_h, std::string& lerr) -> bool {
        const size_t qh = hf_h / rep;
        const size_t r = hf_h % rep;
        const size_t gguf_h = r * nk + qh;
        const size_t src_base = qk_dim + hf_h * dv;
        const size_t dst_base = qk_dim + gguf_h * dv;
        for (size_t d = 0u; d < dv; ++d) {
            float* drow = dst_ch_taps + (dst_base + d) * dconv_m1;
            for (size_t tap = 0u; tap < dconv_m1; ++tap) {
                const float val = src_taps_ch[tap * c_total + src_base + d];
                if (!std::isfinite(val)) {
                    lerr = "mongrelkv: non-finite GDN conv_state V element";
                    return false;
                }
                drow[tap] = val;
            }
        }
        return true;
    };

    if (total < (1024u * 1024u)) {
        if (!run_qk(0u, qk_dim, err)) return false;
        for (size_t hf_h = 0u; hf_h < nv; ++hf_h) {
            if (!run_v_head(hf_h, err)) return false;
        }
        return true;
    }

    constexpr size_t kQkChunk = 1024u;
    const size_t n_qk_chunks = (qk_dim + kQkChunk - 1u) / kQkChunk;
    return mongrelkv_parallel_for(
        n_qk_chunks + nv, 0u,
        [&](size_t task_idx, std::string& lerr) -> bool {
            if (task_idx < n_qk_chunks) {
                const size_t c0 = task_idx * kQkChunk;
                return run_qk(c0, std::min(c0 + kQkChunk, qk_dim), lerr);
            }
            return run_v_head(task_idx - n_qk_chunks, lerr);
        },
        err);
}

bool mongrelkv_mhsp_gdn_conv_shard_tp(const float* src, size_t dconv_m1, size_t nk, size_t dk, size_t nv, size_t dv,
                                      size_t tp_rank, size_t tp_size, std::vector<float>& dst, std::string& err) {
    if (!src || dconv_m1 == 0u || nk == 0u || dk == 0u || nv == 0u || dv == 0u ||
        tp_size == 0u || tp_rank >= tp_size || (nk % tp_size) != 0u || (nv % tp_size) != 0u) {
        err = "mongrelkv: invalid GDN conv_state TP sharding dimensions";
        return false;
    }
    const size_t q_total = nk * dk;
    const size_t k_total = nk * dk;
    const size_t v_total = nv * dv;
    const size_t c_total = q_total + k_total + v_total;
    const size_t q_shard = q_total / tp_size;
    const size_t k_shard = k_total / tp_size;
    const size_t v_shard = v_total / tp_size;
    const size_t c_shard = q_shard + k_shard + v_shard;
    dst.resize(dconv_m1 * c_shard);
    for (size_t r = 0u; r < dconv_m1; ++r) {
        const float* srow = src + r * c_total;
        float* drow = dst.data() + r * c_shard;
        std::memcpy(drow, srow + tp_rank * q_shard, q_shard * sizeof(float));
        std::memcpy(drow + q_shard, srow + q_total + tp_rank * k_shard, k_shard * sizeof(float));
        std::memcpy(drow + q_shard + k_shard, srow + q_total + k_total + tp_rank * v_shard, v_shard * sizeof(float));
    }
    return true;
}

bool mongrelkv_mhsp_ple_conv_to_basalt(const float* src, size_t rows, size_t channels, float* dst, std::string& err) {
    if (!src || !dst || rows == 0u || channels == 0u) {
        err = "mongrelkv: invalid PLE conv dimensions";
        return false;
    }
    const size_t total = rows * channels;
    constexpr size_t kChChunk = 16384u;
    const size_t n_chunks = (channels + kChChunk - 1u) / kChChunk;
    const size_t max_thr = total >= (2u * 1024u * 1024u) ? 0u : 1u;

    return mongrelkv_parallel_for(
        n_chunks, max_thr,
        [&](size_t ci, std::string& lerr) -> bool {
            const size_t c0 = ci * kChChunk;
            const size_t c1 = std::min(c0 + kChChunk, channels);
            for (size_t c = c0; c < c1; ++c) {
                float* dcol = dst + rows * c;
                for (size_t r = 0u; r < rows; ++r) {
                    const float v = src[r * channels + c];
                    if (!std::isfinite(v)) {
                        lerr = "mongrelkv: non-finite PLE conv element";
                        return false;
                    }
                    dcol[r] = v;
                }
            }
            return true;
        },
        err);
}

bool mongrelkv_resolve_qsa_idx_dead(int64_t n_pos, size_t idx_hd, size_t n_rot, float eps, float mscale,
                                    const float* ring, size_t ring_elems, const float* pooled, size_t pooled_elems,
                                    const float* w_k_norm, float* dead_out, std::string& err) {
    if (!dead_out || idx_hd == 0u || n_rot > idx_hd || n_pos <= 0 || !std::isfinite(mscale)) {
        err = "mongrelkv: invalid QSA idx_dead parameters";
        return false;
    }
    if (n_pos < static_cast<int64_t>(MK_MHSP_INDEXER_RING_ENTRIES)) {
        if (!ring || ring_elems < idx_hd || !w_k_norm) {
            err = "mongrelkv: missing raw indexer_ring[0] or indexer.k_norm.weight for n_pos < 64";
            return false;
        }
        double ss = 0.0;
        for (size_t d = 0u; d < idx_hd; ++d) {
            if (!std::isfinite(ring[d]) || !std::isfinite(w_k_norm[d])) {
                err = "mongrelkv: non-finite indexer input";
                return false;
            }
            ss += static_cast<double>(ring[d]) * static_cast<double>(ring[d]);
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(idx_hd) + static_cast<double>(eps));
        for (size_t d = 0u; d < idx_hd; ++d) {
            float y = static_cast<float>(static_cast<double>(ring[d]) * inv * static_cast<double>(w_k_norm[d]));
            if (d < n_rot) y *= mscale;
            if (!std::isfinite(y)) {
                err = "mongrelkv: non-finite QSA idx_dead output";
                return false;
            }
            dead_out[d] = y;
        }
        return true;
    }
    if (!pooled || pooled_elems < idx_hd) {
        err = "mongrelkv: missing normalized indexer_pooled_keys[0] for n_pos >= 64";
        return false;
    }
    for (size_t d = 0u; d < idx_hd; ++d) {
        if (!std::isfinite(pooled[d])) {
            err = "mongrelkv: non-finite indexer_pooled_keys[0]";
            return false;
        }
        dead_out[d] = pooled[d];
    }
    return true;
}

}  // namespace basalt::core
