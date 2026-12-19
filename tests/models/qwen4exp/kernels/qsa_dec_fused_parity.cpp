// tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp - qsa_dec_kv_post / qsa_dec_q_post against the separate kernels the verify
// window ran, including rotated NVFP4 or INT8 appends with a host copy. Checks bitwise parity for windows of
// 1..8 rows at every block phase, with and without a rotary offset, then measures the separate and fused stages.
//   qsa_dec_fused_parity [iters] [split] [nvfp4]
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <bit>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
template <typename T> size_t ndiff(const T* a, const T* b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += std::memcmp(a + i, b + i, sizeof(T)) != 0;
    return c;
}
template <typename T> void cpy(T* dst, const T* src, size_t n) { ck(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToDevice), "cpy"); }

// Cross the first partial block and the final capacity boundary, including a window
// completing two blocks. Only committed rows and the spare may touch the packed pool.
void check_packed_index(const k::QsaShapes& s, const k::RopeScaling& sc, const float* gamma, cudaStream_t cs) {
    constexpr int cells = 32, D = 128, stride = D / 2, rows = cells / 4 + 1, tail = 3 * D;
    constexpr int guarded = (rows + 2) * D;
    auto make_index = [&](int words) {
        auto* pool = dalloc<float>((rows + 2) * words);
        ck(cudaMemset(pool, 0xa5, (rows + 2) * words * sizeof(float)), "index guards");
        return k::QsaIndexerBuffers{dalloc<float>(tail), dalloc<float>(D), pool + words, words, dalloc<int32_t>(1)};
    };
    auto ref = make_index(D), single = make_index(stride), batch = make_index(stride);
    auto fused = make_index(stride), commit = make_index(stride);
    auto* snap = dalloc<float>(tail);
    std::vector<float> keys(cells * D);
    std::mt19937 rng(92);
    std::normal_distribution<float> nd(0.f, 2.f);
    for (float& v : keys) v = nd(rng);
    std::vector<int32_t> positions(cells), steps(cells * k::kStepCount);
    for (int t = 0; t < cells; ++t) {
        positions[t] = t;
        k::qsa_step_fill(steps.data() + t * k::kStepCount, t, s);
    }
    auto* raw = dalloc<float>(keys.size());
    auto* pos = dalloc<int32_t>(positions.size());
    auto* step = dalloc<int32_t>(steps.size());
    up(raw, keys); up(pos, positions); up(step, steps);
    int p = 0;
    for (int n : {1, 2, 1, 8, 7, 5, 8}) {
        for (int t = p; t < p + n; ++t) {
            for (const auto& b : {ref, single})
                k::native_qsa_indexer_append(raw + t * D, pos + t, 0, gamma, 1e-6f, b, s, cells, sc, cs);
        }
        k::native_qsa_indexer_append_batch(raw + p * D, n, p, 0, gamma, 1e-6f, batch, s, cells, sc, cs);
        k::QsaDecKvPost a;
        a.part = 2; a.steps = step + p * k::kStepCount; a.idx_raw = raw + p * D; a.idx_k_norm = gamma;
        a.tail = fused.tail; a.dead = fused.dead; a.pooled = fused.pooled; a.pooled_stride = stride;
        a.block_pos = fused.block_pos; a.max_cells = cells; a.tail_snap = snap;
        k::qsa_dec_kv_post(a, n, s, sc, cs);
        k::QsaCommitLayers c;
        c.layer[0] = {raw + p * D, snap, gamma, commit.tail, commit.dead, commit.pooled, commit.block_pos, cells, stride};
        c.pos = pos + p; c.n_layers = 1; c.n_tok = n; c.epsilon = 1e-6f;
        k::native_qsa_indexer_commit_layers(c, s, sc, cs);
        ck(cudaStreamSynchronize(cs), "packed index");
        p += n;
        const auto fp32 = down(ref.pooled, (p / 4 + 1) * D);
        std::vector<uint16_t> expected(guarded, 0xa5a5);
        std::transform(fp32.begin(), fp32.end(), expected.begin() + D, k::f16_from_f32);
        const auto rt = down(ref.tail, tail), rd = down(ref.dead, D);
        const auto rp = down(ref.block_pos, 1);
        auto compare = [&](const char* name, const k::QsaIndexerBuffers& b) {
            const auto bits = down(reinterpret_cast<const uint16_t*>(b.pooled - stride), guarded);
            const size_t diff = ndiff(bits.data(), expected.data(), guarded) +
                                ndiff(down(b.tail, tail).data(), rt.data(), tail) +
                                ndiff(down(b.dead, D).data(), rd.data(), D) + (down(b.block_pos, 1) != rp);
            if (diff) {
                std::fprintf(stderr, "packed index %s after %d cells: %zu differ\n", name, p, diff);
                ++g_fail;
            }
        };
        compare("single", single); compare("batch", batch); compare("fused", fused); compare("commit", commit);
        float* spare = commit.pooled + (p / 4) * stride;
        ck(cudaMemsetAsync(spare, 0xa5, stride * sizeof(float), cs), "invalidate spare");
        ck(k::qsa_restore_spare(spare, commit.dead, D, stride, cs), "restore spare");
        ck(cudaStreamSynchronize(cs), "restored index");
        compare("restore", commit);
    }
    for (const auto& b : {ref, single, batch, fused, commit}) {
        cudaFree(b.tail); cudaFree(b.dead); cudaFree(b.pooled - b.pooled_stride); cudaFree(b.block_pos);
    }
    cudaFree(snap); cudaFree(raw); cudaFree(pos); cudaFree(step);
    std::printf("packed FP16 index: %d cells, single/batch/fused/commit/restore with guard rows checked\n", p);
}

// one QSA layer's cache and indexer state, twice (reference, fused)
struct State {
    int8_t *kq, *vq, *hkq, *hvq;
    uint8_t *k4, *v4, *hk4, *hv4;
    uint16_t *ks, *vs, *hks, *hvs;
    float *tail, *dead, *pooled, *snap;
    int32_t* bpos;
};
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    const bool split = argc > 2 && std::atoi(argv[2]) != 0;   // kv_post as its two parts
    const bool q4 = argc > 3 && std::atoi(argv[3]) != 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int NKV = (int) s.n_head_kv, HD = (int) s.head_dim, NH = (int) s.n_head, IQ = (int) s.idx_n_head,
              ID = (int) s.idx_dim, P = (int) s.page_size;
    const int max_cells = 4096, pages = max_cells / P, MT = 8;
    const size_t rows = (size_t) pages * NKV * P;
    const int TS = (int) (s.idx_block - 1) * ID;
    const k::RopeScaling& sc = k::rope_scaling();
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 3) % pages;
    for (int i = 5; i < pages; i += 61) table[i] = -1;   // streamed-out pages: host copy only
    int32_t* d_table = dalloc<int32_t>(pages);
    up(d_table, table);
    State st[2]{};
    for (State& x : st) {
        if (q4) {
            const size_t bytes = rows * k::kv_q4_bytes_per_head(HD);
            x.k4 = dalloc<uint8_t>(bytes); x.v4 = dalloc<uint8_t>(bytes);
            x.hk4 = dalloc<uint8_t>(bytes); x.hv4 = dalloc<uint8_t>(bytes);
        } else {
            x.kq = dalloc<int8_t>(rows * HD); x.vq = dalloc<int8_t>(rows * HD);
            x.hkq = dalloc<int8_t>(rows * HD); x.hvq = dalloc<int8_t>(rows * HD);
            x.ks = dalloc<uint16_t>(rows * HD / 64); x.vs = dalloc<uint16_t>(rows * HD / 64);
            x.hks = dalloc<uint16_t>(rows * HD / 64); x.hvs = dalloc<uint16_t>(rows * HD / 64);
        }
        x.tail = dalloc<float>(TS); x.dead = dalloc<float>(ID); x.pooled = dalloc<float>((size_t) (max_cells / 4 + 2) * ID);
        x.snap = dalloc<float>(TS); x.bpos = dalloc<int32_t>(1);
    }
    float *kcur0 = dalloc<float>((size_t) MT * NKV * HD), *kcur[2] = {dalloc<float>((size_t) MT * NKV * HD), dalloc<float>((size_t) MT * NKV * HD)};
    float* vcur = dalloc<float>((size_t) MT * NKV * HD);
    float* vrot = q4 ? dalloc<float>((size_t) MT * NKV * HD) : nullptr;
    float* raw = dalloc<float>((size_t) MT * ID);
    float *knorm = dalloc<float>(HD), *iknorm = dalloc<float>(ID), *qnorm = dalloc<float>(HD), *iqnorm = dalloc<float>(ID);
    float* qfull = dalloc<float>((size_t) MT * NH * 2 * HD);
    float *qcur[2] = {dalloc<float>((size_t) MT * NH * HD), dalloc<float>((size_t) MT * NH * HD)};
    float *qidx0 = dalloc<float>((size_t) MT * IQ * ID), *qidx[2] = {dalloc<float>((size_t) MT * IQ * ID), dalloc<float>((size_t) MT * IQ * ID)};
    int32_t* steps = dalloc<int32_t>((size_t) MT * k::kStepCount);
    int32_t* pos = dalloc<int32_t>((size_t) MT * (NH + NKV + IQ));
    auto rnd = [&](float* d, size_t n, float scale, float off = 0.f) {
        std::vector<float> h(n);
        for (auto& x : h) x = nd(rng) * scale + off;
        up(d, h);
    };
    rnd(knorm, HD, 0.2f, 1.f); rnd(iknorm, ID, 0.2f, 1.f); rnd(qnorm, HD, 0.2f, 1.f); rnd(iqnorm, ID, 0.2f, 1.f);
    cudaStream_t cs;
    ck(cudaStreamCreate(&cs), "stream");
    std::vector<float> k_before_rotation, q_before_rotation;
    auto run = [&](int which, int n, bool capture_rotation_input = false) {
        State& x = st[which];
        float* kc = kcur[which];
        const int32_t* pos_q = pos;
        const int32_t* pos_k = pos + MT * NH;
        const int32_t* pos_i = pos + MT * (NH + NKV);
        k::KvHostPools hp;
        if (q4) { hp.k_q4 = x.hk4; hp.v_q4 = x.hv4; }
        else { hp.k_q = x.hkq; hp.v_q = x.hvq; hp.k_scale = x.hks; hp.v_scale = x.hvs; }
        if (which == 0) {
            k::native_qsa_rms_norm_weighted(kc, knorm, kc, HD, n * NKV, 1e-6f, cs);
            k::native_rope_apply(kc, kc, n * NKV, HD, 64, sc, pos_k, cs);
            k::copy_from_mapped(x.snap, x.tail, TS, cs);
            if (q4) {
                if (capture_rotation_input) {
                    ck(cudaStreamSynchronize(cs), "before K rotation");
                    k_before_rotation = down(kc, (size_t) n * NKV * HD);
                }
                k::fwht256_inplace_cuda(kc, n * NKV, cs);
                k::fwht256_cuda(vcur, vrot, n * NKV, cs);
                for (int t = 0; t < n; ++t)
                    k::kv_append_q4_step(x.k4, x.v4, d_table, steps + t * k::kStepCount, kc + t * NKV * HD,
                                         vrot + t * NKV * HD, s, cs, &hp, true);
            } else {
                for (int t = 0; t < n; ++t)
                    k::kv_append_q8_step(x.kq, x.vq, x.ks, x.vs, d_table, steps + t * k::kStepCount, kc + t * NKV * HD,
                                         vcur + t * NKV * HD, s, cs, &hp);
            }
            const k::QsaIndexerBuffers ib{x.tail, x.dead, x.pooled, (int64_t) ID, x.bpos};
            for (int t = 0; t < n; ++t)
                k::native_qsa_indexer_append(raw + t * ID, steps + t * k::kStepCount + k::kStepPos, 0, iknorm, 1e-6f, ib,
                                             s, max_cells, sc, cs, pos_k + t * NKV);
            ck(cudaMemcpy2DAsync(qcur[0], (size_t) HD * 4, qfull, (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) (n * NH),
                                 cudaMemcpyDeviceToDevice, cs), "split");
            k::native_qsa_rms_norm_weighted(qcur[0], qnorm, qcur[0], HD, n * NH, 1e-6f, cs);
            k::native_rope_apply(qcur[0], qcur[0], n * NH, HD, 64, sc, pos_q, cs);
            if (q4) {
                if (capture_rotation_input) {
                    ck(cudaStreamSynchronize(cs), "before Q rotation");
                    q_before_rotation = down(qcur[0], (size_t) n * NH * HD);
                }
                k::fwht256_inplace_cuda(qcur[0], n * NH, cs);
            }
            k::native_qsa_rms_norm_weighted(qidx[0], iqnorm, qidx[0], ID, n * IQ, 1e-6f, cs);
            k::native_rope_apply(qidx[0], qidx[0], n * IQ, ID, 64, sc, pos_i, cs);
        } else {
            k::QsaDecKvPost a;
            a.kcur = kc; a.vcur = vcur; a.pos_k = pos_k; a.k_norm = knorm; a.steps = steps;
            a.k_q = x.kq; a.v_q = x.vq; a.k_scale = x.ks; a.v_scale = x.vs; a.page_table = d_table; a.host = hp;
            a.k_q4 = x.k4; a.v_q4 = x.v4; a.kv_fp4 = q4;
            a.idx_raw = raw; a.idx_k_norm = iknorm; a.tail = x.tail; a.dead = x.dead; a.pooled = x.pooled; a.pooled_stride = (int) ID;
            a.block_pos = x.bpos; a.tail_snap = x.snap; a.max_cells = max_cells; a.eps = 1e-6f;
            if (split) {   // the indexer part, then the K/V part
                a.part = 2;
                k::qsa_dec_kv_post(a, n, s, sc, cs);
                a.part = 1;
            }
            k::qsa_dec_kv_post(a, n, s, sc, cs);
            k::QsaDecQPost b;
            b.q_full = qfull; b.qcur = qcur[1]; b.pos_q = pos_q; b.q_norm = qnorm; b.q_idx = qidx[1]; b.pos_i = pos_i;
            b.idx_q_norm = iqnorm; b.eps = 1e-6f; b.rot = q4;
            k::qsa_dec_q_post(b, n, s, sc, cs);
        }
    };
    // a sequence of windows of 1..8 rows from cell 0 (every block phase, the spare at cell 0)
    int64_t p = 0;
    size_t bad_windows = 0;
    int windows = 0;
    std::vector<int> ns = {1, 3, 2, 4, 1, 1, 5, 8, 7, 2, 6, 3, 1, 4, 8, 2, 2, 3};
    for (int rep = 0; rep < 40 && p + 8 < max_cells; ++rep) {
        for (int n : ns) {
            if (p + n >= max_cells) break;
            std::vector<int32_t> hs((size_t) MT * k::kStepCount), hp((size_t) MT * (NH + NKV + IQ));
            const int32_t off = rep % 2 ? 37 : 0;   // an image prompt's rotary offset on every other pass
            for (int t = 0; t < n; ++t) {
                k::qsa_step_fill(hs.data() + t * k::kStepCount, p + t, s);
                for (int h = 0; h < NH; ++h) hp[t * NH + h] = (int32_t) (p + t) + off;
                for (int h = 0; h < NKV; ++h) hp[MT * NH + t * NKV + h] = (int32_t) (p + t) + off;
                for (int h = 0; h < IQ; ++h) hp[MT * (NH + NKV) + t * IQ + h] = (int32_t) (p + t) + off;
            }
            up(steps, hs);
            up(pos, hp);
            rnd(kcur0, (size_t) n * NKV * HD, 1.5f);
            rnd(vcur, (size_t) n * NKV * HD, (rep % 5 == 0) ? 1e-3f : 1.0f);
            if (!q4 && rep == 3) {   // extreme V groups - one value past fp16's range, one group all-NaN: both
                                     // writers must clamp them identically (the pools are compared below)
                const float big = 1e8f;
                ck(cudaMemcpy((char*) vcur + 5 * 4, &big, 4, cudaMemcpyHostToDevice), "inject big");
                std::vector<float> nans(64, std::numeric_limits<float>::quiet_NaN());
                ck(cudaMemcpy((char*) vcur + (size_t) HD * 4, nans.data(), nans.size() * 4, cudaMemcpyHostToDevice),
                   "inject nans");
            }
            rnd(raw, (size_t) n * ID, 2.0f);
            rnd(qfull, (size_t) n * NH * 2 * HD, 1.2f);
            rnd(qidx0, (size_t) n * IQ * ID, 1.2f);
            for (int w = 0; w < 2; ++w) {
                cpy(kcur[w], kcur0, (size_t) n * NKV * HD);
                cpy(qidx[w], qidx0, (size_t) n * IQ * ID);
                run(w, n, q4 && p == 0 && w == 0);
            }
            ck(cudaStreamSynchronize(cs), "sync");
            if (q4) {
                const auto k0 = down(kcur[0], (size_t) n * NKV * HD), k1 = down(kcur[1], k0.size());
                const auto q0 = down(qcur[0], (size_t) n * NH * HD), q1 = down(qcur[1], q0.size());
                bad_windows += ndiff(k0.data(), k1.data(), k0.size()) || ndiff(q0.data(), q1.data(), q0.size());
                if (p == 0) {
                    double max_error = 0.0, max_ref = 0.0;
                    auto compare_cpu = [&](const std::vector<float>& src, const std::vector<float>& gpu) {
                        for (size_t row = 0; row < src.size(); row += HD) {
                            for (unsigned d = 0; d < (unsigned) HD; ++d) {
                                double sum = 0.0;
                                for (unsigned j = 0; j < (unsigned) HD; ++j)
                                    sum += (std::popcount(d & j) & 1 ? -1.0 : 1.0) * src[row + j];
                                const double ref = sum / 16.0;
                                max_ref = std::max(max_ref, std::fabs(ref));
                                max_error = std::max(max_error, std::fabs(ref - gpu[row + d]));
                            }
                        }
                    };
                    compare_cpu(k_before_rotation, k1);
                    compare_cpu(q_before_rotation, q1);
                    const double relative = max_error / std::max(max_ref, 1e-30);
                    std::printf("NVFP4 CPU rotation: max abs %.3g | relative max %.3g\n", max_error,
                                relative);
                    if (relative > 1e-6) ++g_fail;
                }
            }
            ++windows;
            p += n;
        }
    }
    // compare the whole state after every window has run through both
    size_t bad = 0;
    auto cmp = [&](const char* what, size_t d) {
        if (d) std::printf("  %s: %zu differ\n", what, d);
        bad += d;
    };
    cmp("windows with different rotated K or Q", bad_windows);
    {
        auto compare_pool = [&](const char* name, const auto* a, const auto* b, size_t count) {
            const auto aa = down(a, count), bb = down(b, count);
            cmp(name, ndiff(aa.data(), bb.data(), count));
        };
        if (q4) {
            const size_t bytes = rows * k::kv_q4_bytes_per_head(HD);
            compare_pool("packed K", st[0].k4, st[1].k4, bytes);
            compare_pool("packed V", st[0].v4, st[1].v4, bytes);
            compare_pool("host packed K", st[0].hk4, st[1].hk4, bytes);
            compare_pool("host packed V", st[0].hv4, st[1].hv4, bytes);
        } else {
            compare_pool("k codes", st[0].kq, st[1].kq, rows * HD);
            compare_pool("v codes", st[0].vq, st[1].vq, rows * HD);
            compare_pool("host k codes", st[0].hkq, st[1].hkq, rows * HD);
            compare_pool("host v codes", st[0].hvq, st[1].hvq, rows * HD);
            compare_pool("k scales", st[0].ks, st[1].ks, rows * HD / 64);
            compare_pool("v scales", st[0].vs, st[1].vs, rows * HD / 64);
            compare_pool("host k scales", st[0].hks, st[1].hks, rows * HD / 64);
            compare_pool("host v scales", st[0].hvs, st[1].hvs, rows * HD / 64);
            long bads = 0;   // no writer may store a non-finite scale, even on a window carrying extreme values
            for (State& x : st) {
                for (const uint16_t* pool : {x.ks, x.vs, x.hks, x.hvs}) {
                    const std::vector<uint16_t> scb = down(pool, rows * HD / 64);
                    for (uint16_t b : scb) bads += std::isfinite(k::f32_from_f16(b)) ? 0 : 1;
                }
            }
            if (bads) std::printf("  %ld stored scale(s) are not finite\n", bads);
            bad += (size_t) bads;   // identical non-finite scales pass the bitwise comparisons above
        }
        auto af = down(st[0].pooled, (size_t) (max_cells / 4 + 2) * ID), bf = down(st[1].pooled, (size_t) (max_cells / 4 + 2) * ID);
        cmp("pooled", ndiff(af.data(), bf.data(), af.size()));
        af = down(st[0].tail, TS); bf = down(st[1].tail, TS);
        cmp("tail", ndiff(af.data(), bf.data(), af.size()));
        af = down(st[0].snap, TS); bf = down(st[1].snap, TS);
        cmp("tail snapshot", ndiff(af.data(), bf.data(), af.size()));
        af = down(st[0].dead, ID); bf = down(st[1].dead, ID);
        cmp("dead", ndiff(af.data(), bf.data(), af.size()));
        auto ai = down(st[0].bpos, 1), bi = down(st[1].bpos, 1);
        cmp("block_pos", ndiff(ai.data(), bi.data(), 1));
        af = down(kcur[0], (size_t) MT * NKV * HD); bf = down(kcur[1], (size_t) MT * NKV * HD);
        cmp("kcur (last window)", ndiff(af.data(), bf.data(), af.size()));
        af = down(qcur[0], (size_t) MT * NH * HD); bf = down(qcur[1], (size_t) MT * NH * HD);
        cmp("qcur (last window)", ndiff(af.data(), bf.data(), af.size()));
        af = down(qidx[0], (size_t) MT * IQ * ID); bf = down(qidx[1], (size_t) MT * IQ * ID);
        cmp("q_idx (last window)", ndiff(af.data(), bf.data(), af.size()));
    }
    if (bad) ++g_fail;
    std::printf("%s: %d windows, %lld cells: %s\n", !q4 ? "int8" : "NVFP4", windows, (long long) p,
                bad ? "FAIL" : "bitwise");
    check_packed_index(s, sc, iknorm, cs);
    // microbench: a window of n rows at a block-completing position
    for (int n : {1, 2, 3, 4, 8}) {
        float ms[2] = {0, 0};
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int w = 0; w < 2; ++w) {
            for (int rep = 0; rep < 2; ++rep) {
                cudaEventRecord(e0, cs);
                for (int it = 0; it < iters; ++it) run(w, n);
                cudaEventRecord(e1, cs);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms[w], e0, e1);
            }
        }
        // Main input/output rows and both packed pools. Ignore indexer metadata and cached norm weights.
        const size_t row_bytes = NKV * HD * 4 * 3 + ID * 4 + NH * HD * 4 * 2 + IQ * ID * 4 * 2;
        const size_t pool_bytes = q4 ? 4 * NKV * k::kv_q4_bytes_per_head(HD)
                                     : 4 * NKV * (HD + HD / k::KV_Q8_GROUP * sizeof(uint16_t));
        const double bytes = (double) n * (row_bytes + pool_bytes);
        std::printf("n %d: separate kernels %7.2f us | fused %6.2f us (%.1f GB/s) | %.2fx\n", n, 1e3 * ms[0] / iters,
                    1e3 * ms[1] / iters, bytes / (1e6 * ms[1] / iters), ms[0] / ms[1]);
    }
    std::printf("%s\n", g_fail ? "qsa_dec_fused_parity: FAIL" : "qsa_dec_fused_parity: OK (bitwise)");
    return g_fail ? 1 : 0;
}
