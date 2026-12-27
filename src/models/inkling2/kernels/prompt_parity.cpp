// src/models/inkling2/kernels/prompt_parity.cpp - the Inkling 2 prompt path's kernels at the model's geometry, each against
// a plain CPU reference (double accumulation) and against the decode kernel it stands in for: the prompt attention (window
// ring with a staged chunk, full cache; fp16, E4M3 and INT8), the router's scores as one product with the shared selection, the
// experts' sort by expert, the softcapped SwiGLU of the MMQ path, and the routed experts as MMQ products (NVFP4 and Q8_0)
// against native_expert_grouped, and the NVFP4 experts on the FP4 tensor cores (moe_fp4, activations as two FP4 terms)
// against a CPU reference that rounds the activations the same way. Rows are checked for not depending on the chunk's width or their place in it, and timed.
// Exit 77 without a GPU.
#include "prompt_parity_common.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;

namespace {

// ---- the dense products ------------------------------------------------------------------------------------------------------

// A Q8_0 matrix [n_out][cols] times a chunk's rows by MMQ (one group, the prompt path's form) against the decode path's
// native_q8_0_mmvq over 8 rows a call, and the controllers' BF16 products by bf16_rows_dot against bf16_gemv_fp32_mmvf_multi.
void test_dense() {
    const int R = 300;
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (const int n_out : {kProjQ, kProjKV, E}) {
        const int cols = n_out == E ? kHeads * kHeadDim : E;
        const size_t row_bytes = (size_t) cols / 32 * 34;
        std::vector<uint8_t> wq((size_t) n_out * row_bytes);
        std::vector<float> wd((size_t) n_out * cols);
        {
            const std::vector<float> w = randn((size_t) n_out * cols, 0.03f);
            for (int r = 0; r < n_out; ++r) {
                tr->from_float_ref(&w[(size_t) r * cols], wq.data() + (size_t) r * row_bytes, cols);
                tr->to_float(wq.data() + (size_t) r * row_bytes, &wd[(size_t) r * cols], cols);
            }
        }
        const std::vector<float> x = randn((size_t) R * cols, 1.0f);
        uint8_t* dw = dev(wq);
        float *dx = dev(x), *y = zeros<float>((size_t) R * n_out), *yd = zeros<float>((size_t) R * n_out);
        void* xq = zeros<uint8_t>(mmq::q8_bytes(R, cols));
        int32_t *ident = zeros<int32_t>(R), *bounds = dev(std::vector<int32_t>{0, R});
        mmq::iota(ident, R, S);
        mmq::load(8, n_out);
        mmq::Context ctx;
        mmq::quantize(dx, nullptr, xq, 8, cols, cols, R, S);
        mmq::Product p;
        p.w = dw;
        p.type = 8;
        p.w_rows = n_out;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(8, n_out, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = R;
        p.max_rows = R;
        p.dst = y;
        p.ld_dst = n_out;
        ctx.run(p, S);
        void* xq8 = zeros<uint8_t>(bk::native_q8_1_bytes(cols, 8));
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::native_quantize_q8_1(dx + (size_t) r0 * cols, xq8, cols, n, S);
            bk::native_q8_0_mmvq(dw, xq8, yd + (size_t) r0 * n_out, cols, n_out, n, S);
        }
        const std::vector<float> got = host(y, (size_t) R * n_out), dec = host(yd, (size_t) R * n_out);
        std::vector<double> ref((size_t) 4 * n_out);
        for (int r = 0; r < 4; ++r)
            for (int o = 0; o < n_out; ++o) {
                double a = 0;
                for (int c = 0; c < cols; ++c) a += (double) wd[(size_t) o * cols + c] * x[(size_t) r * cols + c];
                ref[(size_t) r * n_out + o] = a;
            }
        char name[96];
        std::snprintf(name, sizeof name, "Q8_0 product by MMQ, %d x %d, vs CPU (4 rows)", n_out, cols);
        report(name, std::vector<float>(got.begin(), got.begin() + 4 * n_out), ref, 1e-2);
        report("  vs native_q8_0_mmvq (300 rows)", got, dec, 1e-2);
        const double us = time_us([&] { ctx.run(p, S); });
        std::printf("  %.1f us at 300 rows (%.0f TOP/s)\n", us, 2.0 * R * n_out * cols / us / 1e6);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(y);
        cudaFree(yd);
        cudaFree(xq);
        cudaFree(xq8);
        cudaFree(ident);
        cudaFree(bounds);
    }
    // the controllers: [rank][2E] then [2E][rank], BF16
    {
        const int rank = 64, K2 = 2 * E;
        std::vector<uint16_t> wdn((size_t) rank * K2), wup((size_t) K2 * rank);
        const std::vector<float> a = randn(wdn.size(), 0.02f), b = randn(wup.size(), 0.1f);
        auto bf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16); };
        for (size_t i = 0; i < wdn.size(); ++i) wdn[i] = bf(a[i]);
        for (size_t i = 0; i < wup.size(); ++i) wup[i] = bf(b[i]);
        const std::vector<float> x = randn((size_t) R * K2, 1.0f);
        uint16_t *ddn = dev(wdn), *dup = dev(wup);
        float *dx = dev(x), *h1 = zeros<float>((size_t) R * rank), *h2 = zeros<float>((size_t) R * rank);
        float *o1 = zeros<float>((size_t) R * K2), *o2 = zeros<float>((size_t) R * K2);
        bk::bf16_rows_dot(dx, ddn, h1, R, rank, K2, S);
        bk::bf16_rows_dot(h1, dup, o1, R, K2, rank, S);
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::bf16_gemv_fp32_mmvf_multi(dx + (size_t) r0 * K2, K2, ddn, h2 + (size_t) r0 * rank, rank, K2, rank, n, S);
        }
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::bf16_gemv_fp32_mmvf_multi(h1 + (size_t) r0 * rank, rank, dup, o2 + (size_t) r0 * K2, K2, rank, K2, n, S);
        }
        report("controller down: bf16_rows_dot vs mmvf_multi", host(h1, (size_t) R * rank), host(h2, (size_t) R * rank), 5e-5);   // x as two tf32 terms
        report("controller up: bf16_rows_dot vs mmvf_multi", host(o1, (size_t) R * K2), host(o2, (size_t) R * K2), 1e-5);
        {   // the 8-output tiles against the one-warp form: the same chain per output
            float* h3 = zeros<float>((size_t) R * rank);
            bk::bf16_rows_dot(dx, ddn, h3, R, rank, K2, S, false);
            const std::vector<float> a = host(h1, (size_t) R * rank), b = host(h3, (size_t) R * rank);
            same_bits("controller down: tiles vs one warp", a.data(), b.data(), a.size() * 4);
            const double t_tiles = time_us([&] { bk::bf16_rows_dot(dx, ddn, h1, R, rank, K2, S); });
            const double t_warp = time_us([&] { bk::bf16_rows_dot(dx, ddn, h3, R, rank, K2, S, false); });
            std::printf("  controller down at %d rows: tiles %.1f us, one warp %.1f us\n", R, t_tiles, t_warp);
            cudaFree(h3);
        }
        {   // fused rms_norm_q8_planes_prompt and attn_gate_q8_planes_prompt vs unfused through prefill::q8
            namespace q8 = basalt::prefill::q8;
            const int Rq = 2048;
            constexpr int OCols = kHeads * kHeadDim;
            const std::vector<float> hx = randn((size_t) Rq * E, 1.0f), hw = randn(E, 0.2f, 1.0f);
            const std::vector<float> ha = randn((size_t) Rq * OCols, 1.0f), hyq = randn((size_t) Rq * kProj, 1.0f);
            float *dx2 = dev(hx), *dw2 = dev(hw), *dn = zeros<float>((size_t) Rq * E);
            float *da2 = dev(ha), *dyq2 = dev(hyq), *dg2 = zeros<float>((size_t) Rq * OCols);
            void *act_ref = zeros<uint8_t>(q8::act_bytes(Rq, OCols));
            void *act_new = zeros<uint8_t>(q8::act_bytes(Rq, OCols));
            const int n_out = 256;
            const auto* tr2 = ggml_get_type_traits(GGML_TYPE_Q8_0);
            struct Q8Mat { uint8_t* planes; uint16_t* sc_t; };
            const auto make_q8 = [&](int cols, std::vector<float>& w_deq) -> Q8Mat {
                const size_t rb = (size_t) cols / 32 * 34;
                std::vector<uint8_t> wq((size_t) n_out * rb);
                const std::vector<float> wf = randn((size_t) n_out * cols, 0.03f);
                w_deq.resize((size_t) n_out * cols);
                for (int r = 0; r < n_out; ++r) {
                    tr2->from_float_ref(&wf[(size_t) r * cols], &wq[(size_t) r * rb], cols);
                    tr2->to_float(&wq[(size_t) r * rb], &w_deq[(size_t) r * cols], cols);
                }
                uint8_t* raw = dev(wq);
                uint8_t* pl = zeros<uint8_t>(wq.size());
                uint16_t* sc_t = zeros<uint16_t>(q8::scale_plane_bytes(n_out, cols) / 2);
                bk::wgemm::q8_planes(raw, n_out, cols, pl, S);
                q8::transpose_scales(reinterpret_cast<const uint16_t*>(pl + (size_t) n_out * cols), n_out, cols, sc_t, S);
                cudaStreamSynchronize(S);
                cudaFree(raw);
                return {pl, sc_t};
            };
            std::vector<float> wE_deq, wO_deq;
            Q8Mat wE = make_q8(E, wE_deq), wO = make_q8(OCols, wO_deq);
            float *yref = zeros<float>((size_t) Rq * n_out), *ynew = zeros<float>((size_t) Rq * n_out);

            bk::rms_norm_rows(dx2, dw2, dn, Rq, E, 1e-6f, S);
            q8::quantize(dn, Rq, E, E, act_ref, S);
            q8::gemm(reinterpret_cast<const int8_t*>(wE.planes), wE.sc_t, n_out, E, act_ref, Rq, yref, n_out, q8::Epilogue::Store, S);
            rms_norm_q8_planes_prompt(dx2, dw2, Rq, 1e-6f, act_new, S);
            q8::gemm(reinterpret_cast<const int8_t*>(wE.planes), wE.sc_t, n_out, E, act_new, Rq, ynew, n_out, q8::Epilogue::Store, S);
            const auto yn_host = host(ynew, (size_t) Rq * n_out);
            report("rms_norm_q8_planes_prompt vs unfused (via q8::gemm)", yn_host, host(yref, (size_t) Rq * n_out), 2e-3);
            {   // CPU double reference (8 rows) + position invariance (rows 37..100 alone)
                std::vector<double> ref_n((size_t) 8 * n_out, 0.0);
                for (int r = 0; r < 8; ++r) {
                    double ss = 0.0;
                    for (int c = 0; c < E; ++c) ss += (double) hx[(size_t) r * E + c] * hx[(size_t) r * E + c];
                    const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
                    for (int o = 0; o < n_out; ++o) {
                        double acc = 0.0;
                        for (int c = 0; c < E; ++c) acc += (double) hx[(size_t) r * E + c] * inv * hw[c] * wE_deq[(size_t) o * E + c];
                        ref_n[(size_t) r * n_out + o] = acc;
                    }
                }
                report("rms_norm_q8_planes_prompt vs CPU double (8 rows)", std::vector<float>(yn_host.begin(), yn_host.begin() + 8 * n_out), ref_n, 2e-2);
                const int off_r = 37, sub_r = 64;
                void* act_sub = zeros<uint8_t>(q8::act_bytes(sub_r, E));
                float* ysub = zeros<float>((size_t) sub_r * n_out);
                rms_norm_q8_planes_prompt(dx2 + (size_t) off_r * E, dw2, sub_r, 1e-6f, act_sub, S);
                q8::gemm(reinterpret_cast<const int8_t*>(wE.planes), wE.sc_t, n_out, E, act_sub, sub_r, ysub, n_out, q8::Epilogue::Store, S);
                same_bits("  rms_norm_q8_planes rows 37..100 alone", yn_host.data() + (size_t) off_r * n_out,
                          host(ysub, (size_t) sub_r * n_out).data(), (size_t) sub_r * n_out * 4);
                cudaFree(act_sub);
                cudaFree(ysub);
            }
            const double t_n_old = time_us([&] { bk::rms_norm_rows(dx2, dw2, dn, Rq, E, 1e-6f, S); q8::quantize(dn, Rq, E, E, act_ref, S); });
            const double t_n_new = time_us([&] { rms_norm_q8_planes_prompt(dx2, dw2, Rq, 1e-6f, act_new, S); });
            std::printf("  rms_norm_q8_planes_prompt %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rq, t_n_new, t_n_old, t_n_old / t_n_new);

            attn_gate(da2, dyq2, Rq, dg2, S, kProj);
            q8::quantize(dg2, Rq, OCols, OCols, act_ref, S);
            q8::gemm(reinterpret_cast<const int8_t*>(wO.planes), wO.sc_t, n_out, OCols, act_ref, Rq, yref, n_out, q8::Epilogue::Store, S);
            attn_gate_q8_planes_prompt(da2, dyq2, kProj, Rq, act_new, S);
            q8::gemm(reinterpret_cast<const int8_t*>(wO.planes), wO.sc_t, n_out, OCols, act_new, Rq, ynew, n_out, q8::Epilogue::Store, S);
            const auto yg_host = host(ynew, (size_t) Rq * n_out);
            report("attn_gate_q8_planes_prompt vs unfused (via q8::gemm)", yg_host, host(yref, (size_t) Rq * n_out), 2e-3);
            {   // CPU double reference (8 rows) + position invariance (rows 37..100 alone)
                std::vector<double> ref_g((size_t) 8 * n_out, 0.0);
                for (int r = 0; r < 8; ++r) {
                    for (int o = 0; o < n_out; ++o) {
                        double acc = 0.0;
                        for (int c = 0; c < OCols; ++c) {
                            const double gv = 1.0 / (1.0 + std::exp(-(double) hyq[(size_t) r * kProj + kOffGate + c]));
                            acc += (double) ha[(size_t) r * OCols + c] * gv * wO_deq[(size_t) o * OCols + c];
                        }
                        ref_g[(size_t) r * n_out + o] = acc;
                    }
                }
                report("attn_gate_q8_planes_prompt vs CPU double (8 rows)", std::vector<float>(yg_host.begin(), yg_host.begin() + 8 * n_out), ref_g, 2e-2);
                const int off_r = 37, sub_r = 64;
                void* act_sub = zeros<uint8_t>(q8::act_bytes(sub_r, OCols));
                float* ysub = zeros<float>((size_t) sub_r * n_out);
                attn_gate_q8_planes_prompt(da2 + (size_t) off_r * OCols, dyq2 + (size_t) off_r * kProj, kProj, sub_r, act_sub, S);
                q8::gemm(reinterpret_cast<const int8_t*>(wO.planes), wO.sc_t, n_out, OCols, act_sub, sub_r, ysub, n_out, q8::Epilogue::Store, S);
                same_bits("  attn_gate_q8_planes rows 37..100 alone", yg_host.data() + (size_t) off_r * n_out,
                          host(ysub, (size_t) sub_r * n_out).data(), (size_t) sub_r * n_out * 4);
                cudaFree(act_sub);
                cudaFree(ysub);
            }
            const double t_g_old = time_us([&] { attn_gate(da2, dyq2, Rq, dg2, S, kProj); q8::quantize(dg2, Rq, OCols, OCols, act_ref, S); });
            const double t_g_new = time_us([&] { attn_gate_q8_planes_prompt(da2, dyq2, kProj, Rq, act_new, S); });
            std::printf("  attn_gate_q8_planes_prompt %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rq, t_g_new, t_g_old, t_g_old / t_g_new);

            for (void* q : {(void*) dx2, (void*) dw2, (void*) dn, (void*) da2, (void*) dyq2, (void*) dg2,
                            act_ref, act_new, (void*) wE.planes, (void*) wE.sc_t, (void*) wO.planes, (void*) wO.sc_t,
                            (void*) yref, (void*) ynew})
                cudaFree(q);
        }
        {   // fused ctrl_down_prompt + ctrl_up_blend_prompt vs unfused (ctrl_pair_norm + bf16_rows_dot + ctrl_blend) and CPU
            const int Rc = 2048;
            const std::vector<float> hd = randn((size_t) Rc * E, 1.0f), hm = randn((size_t) Rc * E, 1.0f);
            float *d_dest = dev(hd), *d_msg = dev(hm), *d_pair = zeros<float>((size_t) Rc * K2);
            float *d_h_ref = zeros<float>((size_t) Rc * rank), *d_h_new = zeros<float>((size_t) Rc * rank);
            float *d_o_ref = zeros<float>((size_t) Rc * E), *d_o_new = zeros<float>((size_t) Rc * E);
            ctrl_pair_norm(d_dest, d_msg, Rc, d_pair, S);
            bk::bf16_rows_dot(d_pair, ddn, d_h_ref, Rc, rank, K2, S);
            bk::bf16_rows_dot(d_h_ref, dup, d_pair, Rc, K2, rank, S);
            ctrl_blend(d_dest, d_msg, d_pair, Rc, d_o_ref, S);
            ctrl_down_prompt(d_dest, d_msg, ddn, Rc, rank, d_h_new, S);
            ctrl_up_blend_prompt(d_dest, d_msg, d_h_new, dup, Rc, rank, d_o_new, S);
            report("ctrl_down_prompt vs unfused", host(d_h_new, (size_t) Rc * rank), host(d_h_ref, (size_t) Rc * rank), 5e-5);
            report("ctrl_up_blend_prompt vs unfused", host(d_o_new, (size_t) Rc * E), host(d_o_ref, (size_t) Rc * E), 5e-5);
            // Position invariance: slice rows [37..100) alone must give identical bits
            const int off_r = 37, sub_r = 64;
            float *d_h_sub = zeros<float>((size_t) sub_r * rank), *d_o_sub = zeros<float>((size_t) sub_r * E);
            ctrl_down_prompt(d_dest + (size_t) off_r * E, d_msg + (size_t) off_r * E, ddn, sub_r, rank, d_h_sub, S);
            ctrl_up_blend_prompt(d_dest + (size_t) off_r * E, d_msg + (size_t) off_r * E, d_h_sub, dup, sub_r, rank, d_o_sub, S);
            const auto full_o = host(d_o_new, (size_t) Rc * E), sub_o = host(d_o_sub, (size_t) sub_r * E);
            same_bits("ctrl_prompt rows 37..100 alone", full_o.data() + (size_t) off_r * E, sub_o.data(), sub_o.size() * 4);
            // CPU double reference on first 8 rows
            std::vector<double> ref_o((size_t) 8 * E);
            for (int r = 0; r < 8; ++r) {
                double sd = 0, sm = 0;
                for (int c = 0; c < E; ++c) { sd += (double) hd[(size_t) r * E + c] * hd[(size_t) r * E + c]; sm += (double) hm[(size_t) r * E + c] * hm[(size_t) r * E + c]; }
                const double id = 1.0 / std::sqrt(sd / E + 1e-6), im = 1.0 / std::sqrt(sm / E + 1e-6);
                std::vector<double> hrow(rank, 0.0);
                auto bf2d = [](uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return (double) f; };
                for (int o = 0; o < rank; ++o) {
                    double s = 0;
                    for (int c = 0; c < E; ++c) s += bf2d(wdn[(size_t) o * K2 + c]) * hd[(size_t) r * E + c] * id;
                    for (int c = 0; c < E; ++c) s += bf2d(wdn[(size_t) o * K2 + E + c]) * hm[(size_t) r * E + c] * im;
                    hrow[o] = s;
                }
                for (int c = 0; c < E; ++c) {
                    double sg = 0, sf = 0;
                    for (int o = 0; o < rank; ++o) {
                        sg += bf2d(wup[(size_t) c * rank + o]) * hrow[o];
                        sf += bf2d(wup[(size_t) (E + c) * rank + o]) * hrow[o];
                    }
                    ref_o[(size_t) r * E + c] = (1.0 - std::tanh(sf)) * hd[(size_t) r * E + c] + std::tanh(sg) * hm[(size_t) r * E + c];
                }
            }
            report("ctrl_prompt vs CPU double (8 rows)", host(d_o_new, (size_t) 8 * E), ref_o, 5e-5);
            const double t_old = time_us([&] {
                ctrl_pair_norm(d_dest, d_msg, Rc, d_pair, S);
                bk::bf16_rows_dot(d_pair, ddn, d_h_ref, Rc, rank, K2, S);
                bk::bf16_rows_dot(d_h_ref, dup, d_pair, Rc, K2, rank, S);
                ctrl_blend(d_dest, d_msg, d_pair, Rc, d_o_ref, S);
            });
            const double t_new = time_us([&] {
                ctrl_down_prompt(d_dest, d_msg, ddn, Rc, rank, d_h_new, S);
                ctrl_up_blend_prompt(d_dest, d_msg, d_h_new, dup, Rc, rank, d_o_new, S);
            });
            std::printf("  controller fused at %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rc, t_new, t_old, t_old / t_new);
            cudaFree(d_dest); cudaFree(d_msg); cudaFree(d_pair);
            cudaFree(d_h_ref); cudaFree(d_h_new); cudaFree(d_o_ref); cudaFree(d_o_new);
            cudaFree(d_h_sub); cudaFree(d_o_sub);
        }
        cudaFree(ddn);
        cudaFree(dup);
        cudaFree(dx);
        cudaFree(h1);
        cudaFree(h2);
        cudaFree(o1);
        cudaFree(o2);
    }
}
}  // namespace

int main(int argc, char** argv) {
    bool attn_only = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--attention-only") attn_only = true;
        else if (std::string(argv[i]) == "--no-bench") g_no_bench = true;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    cudaStreamCreate(&S);
    if (attn_only) {
        test_attention_prompt();
        std::printf("inkling2_prompt_parity (attention): %d failures\n", failures);
        return failures ? 1 : 0;
    }
    test_dense();
    test_attention_prompt();
    test_stage_to_ring();
    test_router();
    test_sort();
    test_swiglu();
    test_experts(40);
    test_experts_fp4();
    test_experts(8);
    std::printf("inkling2_prompt_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
