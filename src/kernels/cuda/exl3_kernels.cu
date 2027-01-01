// src/kernels/cuda/exl3_kernels.cu - see include/basalt/kernels/exl3_kernels.hpp.
//
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <algorithm>


// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "exl3_common.cuh"
#include "exl3_in_out.cuh"
#include "exl3_rows.cuh"
#include "exl3_mul1_band_pair.cuh"
#include "exl3_dequant.cuh"
#include "exl3_launch.cuh"

namespace basalt::kernels {

bool exl3_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    // the dequantizer's grid y is n_out / 128
    const bool pair = cpu::stq_pair_supported(gu_type) && cpu::stq_pair_supported(d_type);
    return (pair || (cpu::exl3_supported(gu_type) && cpu::exl3_supported(d_type))) && n_embd > 0 && n_ff > 0 &&
           n_embd % kHad == 0 && n_ff % kHad == 0 && n_embd / kHad <= 65535 && n_ff / kHad <= 65535;
}

NativeExpertLayout exl3_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.up_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    const bool pair = cpu::stq_pair_supported(gu_type);
    L.gu_row = pair ? cpu::stq_pair_matrix_bytes(gu_type, n_embd, 1) : cpu::exl3_matrix_bytes(gu_type, n_embd, 1);
    L.up_row = L.gu_row;
    L.d_row = pair ? cpu::stq_pair_matrix_bytes(d_type, n_ff, 1) : cpu::exl3_matrix_bytes(d_type, n_ff, 1);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row + cpu::exl3_vec_bytes(n_embd, n_ff);
    return L;
}

// [2 cap][n_embd] of split gate and up inputs, [2 cap][n_ff] of their inner products, [cap][n_ff] of split down
// inputs, [cap][n_embd] of its inner products
size_t exl3_expert_scratch_bytes(int64_t cap, int64_t n_embd, int64_t n_ff) {
    const size_t c = (size_t) cap, f = sizeof(float), h = sizeof(__half);
    auto split = [&](size_t rows, int64_t n) { return 2 * al256(rows * (size_t) n * h) + al256(rows * (size_t) (n / kHad) * f); };
    return split(2 * c, n_embd) + al256(2 * c * (size_t) n_ff * f) + split(c, n_ff) + al256(c * (size_t) n_embd * f);
}

void exl3_copy_rows(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    load_modules();
    if ((((uintptr_t) x | (uintptr_t) y) & 15u) == 0 && (n & 3) == 0) {
        const long long n4 = (long long) (n >> 2);
        exl3_copy_f4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const float4*) x, (float4*) y, n4);
    } else {
        exl3_copy_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, y, (long long) n);
    }
    check("exl3_copy_rows");
}

void exl3_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, float swiglu_limit, float gate_softcap, float up_softcap) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!exl3_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff)) {
        basalt::log::error("basalt", "exl3_expert_grouped: types %d / %d at %lld x %lld", L.gu_type, L.d_type,
                           (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    if (cap_entries > 65535 || cap_groups > 65535) {   // grid y
        basalt::log::error("basalt", "exl3_expert_grouped: %lld entries, %lld groups", (long long) cap_entries,
                           (long long) cap_groups);
        std::exit(1);
    }
    load_modules();
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    uint8_t* p = (uint8_t*) scratch;
    auto split = [&](size_t rows, int n) {
        ActRef r;
        r.hi = (__half*) p;
        p += al256(rows * (size_t) n * sizeof(__half));
        r.lo = (__half*) p;
        p += al256(rows * (size_t) n * sizeof(__half));
        r.inv = (float*) p;
        p += al256(rows * (size_t) (n / kHad) * f);
        return r;
    };
    const ActRef xa = split(2 * c, ne);
    float* gu = (float*) p;
    p += al256(2 * c * (size_t) nf * f);
    const ActRef ha = split(c, nf);
    float* dn = (float*) p;
    const size_t vec_off = L.bytes - cpu::exl3_vec_bytes(ne, nf);
    const unsigned gy = (unsigned) ((grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups);
    const unsigned ce = (unsigned) cap_entries;

    exl3_in_kernel<<<dim3((unsigned) (2 * ne / kHad), ce), kHad, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x, xa, vec_off,
                                                                       nullptr, ne, nf, (long long) cap_entries);
    PdlScope pdl(true);   // the four after the first start early (the plan and the weights predate the call)
    RowsArgs a{grp_ptr, grp_start, n_groups, xa, gu, 0, L.up_off, (long long) cap_entries, 2, ne, nf};
    if (cpu::stq_pair_supported(L.gu_type))
        launch_pair_rate(cpu::stq_pair_n(L.gu_type), cpu::stq_pair_window(L.gu_type), dim3((unsigned) (2 * nf / 16), gy), s, a);
    else launch_rows(cpu::exl3_k2(L.gu_type), dim3((unsigned) (2 * nf / 16), gy), s, a);
    launch_pdl(exl3_mid_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               (const float*) gu, ha, vec_off, (const uint32_t*) nullptr, ne, nf, (long long) cap_entries, swiglu_limit,
               gate_softcap, up_softcap);
    RowsArgs d{grp_ptr, grp_start, n_groups, ha, dn, L.down_off, (size_t) 0, (long long) cap_entries, 1, nf, ne};
    if (cpu::stq_pair_supported(L.d_type))
        launch_pair_rate(cpu::stq_pair_n(L.d_type), cpu::stq_pair_window(L.d_type), dim3((unsigned) (ne / 16), gy), s, d);
    else launch_rows(cpu::exl3_k2(L.d_type), dim3((unsigned) (ne / 16), gy), s, d);
    launch_pdl(exl3_out_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups, ent_dst,
               (const float*) dn, out, vec_off, (const uint32_t*) nullptr, ne, nf);
    check("exl3_expert_grouped");
}

void exl3_expert_grouped_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, const uint32_t* grp_vec_off, const uint32_t* grp_down_off,
                            const int32_t* gu_grp_idx, const Exl3RateBucket* gu_buckets, int n_gu_buckets,
                            const int32_t* d_grp_idx, const Exl3RateBucket* d_buckets, int n_d_buckets,
                            int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                            float swiglu_limit, float gate_softcap, float up_softcap) {
    if (cap_entries <= 0 || n_gu_buckets <= 0 || n_d_buckets <= 0) return;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kHad != 0 || n_ff % kHad != 0 || cap_entries > 65535) {
        basalt::log::error("basalt", "exl3_expert_grouped_v8: bad geometry %lld x %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) cap_entries);
        std::exit(1);
    }
    load_modules();
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    uint8_t* p = (uint8_t*) scratch;
    auto split = [&](size_t rows, int n) {
        ActRef r;
        r.hi = (__half*) p;
        p += al256(rows * (size_t) n * sizeof(__half));
        r.lo = (__half*) p;
        p += al256(rows * (size_t) n * sizeof(__half));
        r.inv = (float*) p;
        p += al256(rows * (size_t) (n / kHad) * f);
        return r;
    };
    const ActRef xa = split(2 * c, ne);
    float* gu = (float*) p;
    p += al256(2 * c * (size_t) nf * f);
    const ActRef ha = split(c, nf);
    float* dn = (float*) p;
    const unsigned ce = (unsigned) cap_entries;

    exl3_in_kernel<<<dim3((unsigned) (2 * ne / kHad), ce), kHad, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                                                                         0, grp_vec_off, ne, nf, (long long) cap_entries);
    PdlScope pdl(true);
    if (!try_launch_pair_v8(grp_ptr, grp_start, gu_grp_idx, nullptr, gu_buckets, n_gu_buckets, xa, gu,
                            (long long) cap_entries, 2, ne, nf, s)) {
        for (int bi = 0; bi < n_gu_buckets; ++bi) {
            const Exl3RateBucket& b = gu_buckets[bi];
            if (b.count <= 0) continue;
            RowsArgs a{grp_ptr, grp_start, n_groups, xa, gu, 0, b.up_off, (long long) cap_entries, 2, ne, nf,
                       gu_grp_idx + b.off, nullptr, b.count};
            const dim3 grid((unsigned) (2 * nf / 16), (unsigned) b.count);
            if (cpu::stq_pair_supported(b.type))
                launch_pair_rate(cpu::stq_pair_n(b.type), cpu::stq_pair_window(b.type), grid, s, a);
            else launch_rows(cpu::exl3_k2(b.type), grid, s, a);
        }
    }
    launch_pdl(exl3_mid_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               (const float*) gu, ha, (size_t) 0, grp_vec_off, ne, nf, (long long) cap_entries, swiglu_limit,
               gate_softcap, up_softcap);
    if (!try_launch_pair_v8(grp_ptr, grp_start, d_grp_idx, grp_down_off, d_buckets, n_d_buckets, ha, dn,
                            (long long) cap_entries, 1, nf, ne, s)) {
        for (int bi = 0; bi < n_d_buckets; ++bi) {
            const Exl3RateBucket& b = d_buckets[bi];
            if (b.count <= 0) continue;
            RowsArgs d{grp_ptr, grp_start, n_groups, ha, dn, 0, (size_t) 0, (long long) cap_entries, 1, nf, ne,
                       d_grp_idx + b.off, grp_down_off, b.count};
            const dim3 grid((unsigned) (ne / 16), (unsigned) b.count);
            if (cpu::stq_pair_supported(b.type))
                launch_pair_rate(cpu::stq_pair_n(b.type), cpu::stq_pair_window(b.type), grid, s, d);
            else launch_rows(cpu::exl3_k2(b.type), grid, s, d);
        }
    }
    launch_pdl(exl3_out_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups, ent_dst,
               (const float*) dn, out, (size_t) 0, grp_vec_off, ne, nf);
    check("exl3_expert_grouped_v8");
}

Exl3ExpertDesc exl3_expert_desc_pair1(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    if (!cpu::stq_pair_supported(gu_type) || !cpu::stq_pair_supported(d_type) ||
        !exl3_expert_supported(gu_type, d_type, n_embd, n_ff)) {
        basalt::log::error("basalt", "exl3_expert_desc_pair1: unsupported types %d / %d at %lld x %lld",
                           gu_type, d_type, (long long) n_embd, (long long) n_ff);
        std::exit(1);
    }
    const NativeExpertLayout L = exl3_expert_layout(gu_type, d_type, n_embd, n_ff);
    const int gn = cpu::stq_pair_n(gu_type);
    const int dn = cpu::stq_pair_n(d_type);
    // Direct host index, not pair_row(): pair_row() is __host__ __device__, and with a runtime rate its device
    // form cannot read this internal-linkage table (nvcc: undefined in device code).
    const PairRow gpr = kPairRows[(gn - cpu::kStqPairMinN) / 2];
    const PairRow dpr = kPairRows[(dn - cpu::kStqPairMinN) / 2];
    Exl3ExpertDesc d{};
    d.vec_off = (uint32_t) (L.bytes - cpu::exl3_vec_bytes(n_embd, n_ff));
    d.up_off = (uint32_t) L.up_off;
    d.down_off = (uint32_t) L.down_off;
    d.gu_n = (uint16_t) gn;
    d.d_n = (uint16_t) dn;
    d.gu_window = (uint16_t) cpu::stq_pair_window(gu_type);
    d.d_window = (uint16_t) cpu::stq_pair_window(d_type);
    d.gu_mult = gpr.mult;
    d.gu_mask0 = gpr.mask0;
    d.gu_mask1 = pair_mask1_rot3(gpr);
    d.d_mult = dpr.mult;
    d.d_mask0 = dpr.mask0;
    d.d_mask1 = pair_mask1_rot3(dpr);
    return d;
}

bool exl3_expert_v8_dev_supported(int64_t n_embd, int64_t n_ff) noexcept {
    const auto ok = [](int64_t n) { return n > 0 && n % kHad == 0 && pair_v8_warps((int) n) != 8; };
    return ok(n_embd) && ok(n_ff);
}

void exl3_expert_grouped_v8_dev(int64_t n_embd, int64_t n_ff, const Exl3ExpertDesc* expert_descs,
                                const int32_t* ent_expert_ids, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                                void* scratch, float* out, void* stream, int64_t grid_groups, float swiglu_limit) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!exl3_expert_v8_dev_supported(n_embd, n_ff) || cap_entries > 65535 || !expert_descs || !ent_expert_ids) {
        basalt::log::error("basalt", "exl3_expert_grouped_v8_dev: bad geometry %lld x %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) cap_entries);
        std::exit(1);
    }
    load_modules();
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    uint8_t* p = (uint8_t*) scratch;
    auto take = [&](size_t bytes) {
        uint8_t* r = p;
        p += al256(bytes);
        return r;
    };
    ActRef xa{(__half*) take(2 * c * (size_t) ne * 2), (__half*) take(2 * c * (size_t) ne * 2),
              (float*) take(2 * c * (size_t) (ne / kHad) * f)};
    ActRef ha{(__half*) take(c * (size_t) nf * 2), (__half*) take(c * (size_t) nf * 2),
              (float*) take(c * (size_t) (nf / kHad) * f)};
    float* gu = (float*) take(2 * c * (size_t) nf * f);
    float* dn = (float*) take(c * (size_t) ne * f);
    const unsigned ce = (unsigned) cap_entries;
    const unsigned gg = (unsigned) ((grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups);
    // Plain launch: exl3_in_stage has no pdl_wait and reads the plan arrays written before this call; the four
    // dependent stages below use launch_pdl inside the caller's PdlScope (and prefetch weights ahead of pdl_wait).
    exl3_in_v8_dev_kernel<<<dim3((unsigned) (2 * ne / kHad), ce), kHad, 0, s>>>(
        grp_ptr, grp_start, n_groups, ent_tok, ent_dst, ent_expert_ids, expert_descs, x, xa, ne, nf,
        (long long) cap_entries);
    auto launch_pair_dev = [&](const PairV8DevArgs& a) {
        const bool use_band_pair = (a.n_out % 32 == 0) && ((long long) a.n_mat * (a.n_out / 32) * gg >= 512);
        const dim3 grid((unsigned) (a.n_mat * (a.n_out / (use_band_pair ? 32 : 16))), gg);
        if (pair_v8_warps(a.n_in) == 4) launch_pair<4>(a, grid, use_band_pair, s);
        else launch_pair<5>(a, grid, use_band_pair, s);
    };
    launch_pair_dev(PairV8DevArgs{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, xa, gu,
                                  (long long) cap_entries, 2, ne, nf, 0});
    launch_pdl(exl3_mid_v8_dev_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               ent_dst, ent_expert_ids, expert_descs, (const float*) gu, ha, ne, nf, (long long) cap_entries,
               swiglu_limit);
    launch_pair_dev(PairV8DevArgs{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, ha, dn,
                                  (long long) cap_entries, 1, nf, ne, 1});
    launch_pdl(exl3_out_v8_dev_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               ent_dst, ent_expert_ids, expert_descs, (const float*) dn, out, ne, nf);
    check("exl3_expert_grouped_v8_dev");
}

const float* exl3_expert_hidden(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, int64_t cap_entries,
                                void* scratch, void* stream, float swiglu_limit,
                                float gate_softcap, float up_softcap) {
    if (cap_entries <= 0) return nullptr;
    if (!exl3_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff) || cap_entries > 65535 || !grp_ptr) {
        basalt::log::error("basalt", "exl3_expert_hidden: types %d / %d at %lld x %lld, entries %lld", L.gu_type,
                           L.d_type, (long long) L.n_embd, (long long) L.n_ff, (long long) cap_entries);
        std::exit(1);
    }
    load_modules();
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    const size_t xa_bytes = 2 * al256(2 * c * (size_t) ne * sizeof(__half)) + al256(2 * c * (size_t) (ne / kHad) * f);
    float* gu = (float*) ((uint8_t*) scratch + xa_bytes);
    const size_t vec_off = L.bytes - cpu::exl3_vec_bytes(ne, nf);
    exl3_hidden_kernel<<<dim3((unsigned) (nf / kHad), (unsigned) cap_entries), kHad, 0, s>>>(
        grp_ptr, grp_start, n_groups, gu, vec_off, nullptr, ne, nf, (long long) cap_entries, swiglu_limit,
        gate_softcap, up_softcap);
    check("exl3_expert_hidden");
    return gu;
}

const float* exl3_expert_hidden_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const uint32_t* grp_vec_off,
                                   int64_t cap_entries, void* scratch, void* stream, float swiglu_limit,
                                   float gate_softcap, float up_softcap) {
    if (cap_entries <= 0) return nullptr;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kHad != 0 || n_ff % kHad != 0 || cap_entries > 65535 || !grp_ptr ||
        !grp_vec_off) {
        basalt::log::error("basalt", "exl3_expert_hidden_v8: bad geometry %lld x %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) cap_entries);
        std::exit(1);
    }
    load_modules();
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    const size_t xa_bytes = 2 * al256(2 * c * (size_t) ne * sizeof(__half)) + al256(2 * c * (size_t) (ne / kHad) * f);
    float* gu = (float*) ((uint8_t*) scratch + xa_bytes);
    exl3_hidden_kernel<<<dim3((unsigned) (nf / kHad), (unsigned) cap_entries), kHad, 0, s>>>(
        grp_ptr, grp_start, n_groups, gu, (size_t) 0, grp_vec_off, ne, nf, (long long) cap_entries, swiglu_limit,
        gate_softcap, up_softcap);
    check("exl3_expert_hidden_v8");
    return gu;
}

const float* exl3_expert_hidden_v8_dev(int64_t n_embd, int64_t n_ff, const Exl3ExpertDesc* expert_descs,
                                       const int32_t* ent_expert_ids, const unsigned long long* grp_ptr,
                                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                       int64_t cap_entries, void* scratch, void* stream, float swiglu_limit) {
    if (cap_entries <= 0) return nullptr;
    if (!exl3_expert_v8_dev_supported(n_embd, n_ff) || cap_entries > 65535 || !expert_descs || !ent_expert_ids ||
        !grp_ptr || !ent_dst) {
        basalt::log::error("basalt", "exl3_expert_hidden_v8_dev: bad geometry %lld x %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) cap_entries);
        std::exit(1);
    }
    load_modules();
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    // Matches exl3_expert_grouped_v8_dev's scratch layout: xa, then ha, then gu.
    const size_t xa_bytes = 2 * al256(2 * c * (size_t) ne * sizeof(__half)) + al256(2 * c * (size_t) (ne / kHad) * f);
    const size_t ha_bytes = 2 * al256(c * (size_t) nf * sizeof(__half)) + al256(c * (size_t) (nf / kHad) * f);
    float* gu = (float*) ((uint8_t*) scratch + xa_bytes + ha_bytes);
    exl3_hidden_v8_dev_kernel<<<dim3((unsigned) (nf / kHad), (unsigned) cap_entries), kHad, 0, s>>>(
        grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, gu, ne, nf, (long long) cap_entries,
        swiglu_limit);
    check("exl3_expert_hidden_v8_dev");
    return gu;
}

void exl3_dequant_gu_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    exl3_dequant_gu_f16_multi(L, &blob, &dst, 1, stream);
}

void exl3_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream) {
    if (n <= 0) return;
    n = std::min(n, kDqBatch);
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    DqArgs a{};
    for (int i = 0; i < n; ++i) {
        const uint8_t* b = (const uint8_t*) blobs[i];
        const __half* vec = (const __half*) (b + L.bytes - cpu::exl3_vec_bytes(ne, nf));
        for (int mat = 0; mat < 2; ++mat) {   // row 2 r = gate r, row 2 r + 1 = up r
            DqMat& M = a.m[2 * i + mat];
            M.w = (const uint32_t*) (b + (mat ? L.up_off : 0));
            M.suh = vec + (mat ? ne + nf : 0);
            M.svh = vec + ne + (mat ? ne + nf : 0);
            M.dst = dst[i];
            M.n_in = ne; M.n_out = nf; M.row_mul = 2; M.row_add = mat;
        }
    }
    dequant_matrices(L.gu_type, a, 2 * n, (cudaStream_t) stream);
}

void exl3_dequant_down_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    exl3_dequant_down_f16_multi(L, &blob, &dst, 1, stream);
}

void exl3_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream) {
    if (n <= 0) return;
    n = std::min(n, kDqBatch);
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    DqArgs a{};
    for (int i = 0; i < n; ++i) {
        const uint8_t* b = (const uint8_t*) blobs[i];
        const __half* vec = (const __half*) (b + L.bytes - cpu::exl3_vec_bytes(ne, nf)) + 2 * (ne + nf);
        DqMat& M = a.m[i];
        M.w = (const uint32_t*) (b + L.down_off);
        M.suh = vec; M.svh = vec + nf;
        M.dst = dst[i];
        M.n_in = nf; M.n_out = ne; M.row_mul = 1; M.row_add = 0;
    }
    dequant_matrices(L.d_type, a, n, (cudaStream_t) stream);
}

void exl3_dequant_expert_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst_gu, uint16_t* dst_dn,
                             void* stream) {
    if (L.gu_type != L.d_type) {
        exl3_dequant_gu_f16(L, blob, dst_gu, stream);
        exl3_dequant_down_f16(L, blob, dst_dn, stream);
        return;
    }
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const uint8_t* b = (const uint8_t*) blob;
    const __half* vec = (const __half*) (b + L.bytes - cpu::exl3_vec_bytes(ne, nf));
    DqArgs a{};
    for (int mat = 0; mat < 2; ++mat) {
        DqMat& M = a.m[mat];
        M.w = (const uint32_t*) (b + (mat ? L.up_off : 0));
        M.suh = vec + (mat ? ne + nf : 0);
        M.svh = vec + ne + (mat ? ne + nf : 0);
        M.dst = dst_gu;
        M.n_in = ne; M.n_out = nf; M.row_mul = 2; M.row_add = mat;
    }
    {
        const __half* dvec = vec + 2 * (ne + nf);
        DqMat& M = a.m[2];
        M.w = (const uint32_t*) (b + L.down_off);
        M.suh = dvec; M.svh = dvec + nf;
        M.dst = dst_dn;
        M.n_in = nf; M.n_out = ne; M.row_mul = 1; M.row_add = 0;
    }
    dequant_matrices(L.gu_type, a, 3, (cudaStream_t) stream);
}

}  // namespace basalt::kernels
