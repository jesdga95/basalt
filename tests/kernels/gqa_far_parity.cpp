// tests/kernels/gqa_far_parity.cpp - a cache split in two places (KvFar, basalt/kernels/gqa_attn.hpp): the cells from `at` on
// in other buffers, page-locked device-mapped host memory for decode (K/V streaming) or a device copy for prompt chunks.
// At the Qwen3.5-27B attention geometry (24 query heads, 4 KV heads, 256 wide), fp16, int8 and nvfp4 caches, a split that
// falls inside a decode chunk and a prompt key tile:
//
//   - attn_qk_prepare and attn_qk_prepare_bf16 write each cell where it lives: the two buffers hold the one-buffer bytes;
//   - gqa_decode_attn (windows of 1 to kGqaMaxWindow rows, host and device first cell, plus all-far and strided nvfp4),
//     gqa_decode_attn_segs, gqa_prompt_attn and gqa_prompt_attn_bf16 (fp16 and int8, narrow, split and 8-warp launches)
//     are bitwise their one-buffer launches.
//
// `--bench`: a decode row and an 8-row window over 128K cells with none, half and all of them in host memory (the bus
// reads they cost).  Exit 77 without a GPU.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int NH = 24, NKV = 4, HD = 256, ROW = NKV * HD;   // ROW: values of one cell

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void* dev_bytes(size_t n) {
    if (n == 0) return nullptr;
    void* p = nullptr;
    ck(cudaMalloc(&p, n), "cudaMalloc");
    return p;
}
void* host_bytes(size_t n) {   // page-locked, device-mapped: the same address on the card
    void* p = nullptr;
    ck(cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    return p;
}

// One layer's cache of `cells` cells: one buffer (`one`), and the same cells split at `at` (`near` on the card, `far` in
// host memory or on the card).  fp16 K/V, int8 codes with fp16 scales, or NVFP4 codes with E4M3 scales.
enum class KvFmt { F16, I8, F4 };

struct Cache {
    KvFmt fmt = KvFmt::F16;
    int64_t cells = 0, at = 0;
    uint16_t *k = nullptr, *v = nullptr;            // one buffer, fp16
    basalt::kernels::KvInt8 q8;                     // one buffer, int8 / nvfp4
    uint16_t *nk = nullptr, *nv = nullptr;          // split: near_p
    basalt::kernels::KvInt8 n8;
    basalt::kernels::KvFar far_kv;                     // split: far
    size_t bytes(int64_t n, bool scales) const {
        if (fmt == KvFmt::F16) return (size_t) n * ROW * 2;
        if (fmt == KvFmt::I8) return (size_t) n * ROW / (scales ? 32 : 1);
        return (size_t) n * ROW / (scales ? 16 : 2);
    }

    bool on_host = false;
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    ~Cache() {
        for (void* p : {(void*) k, (void*) v, (void*) nk, (void*) nv, (void*) q8.k, (void*) q8.v, (void*) q8.ks, (void*) q8.vs,
                        (void*) n8.k, (void*) n8.v, (void*) n8.ks, (void*) n8.vs})
            if (p) cudaFree(p);
        for (void* p : {(void*) far_kv.k, (void*) far_kv.v, (void*) far_kv.q8.k, (void*) far_kv.q8.v, (void*) far_kv.q8.ks, (void*) far_kv.q8.vs})
            if (p) (void) (on_host ? cudaFreeHost(p) : cudaFree(p));
    }
    Cache(KvFmt f, int64_t n, int64_t split, bool far_on_host, std::mt19937& rng) : fmt(f), cells(n), at(split), on_host(far_on_host) {
        far_kv.at = split;
        const auto alloc_far = [&](size_t b) { return far_on_host ? host_bytes(b) : dev_bytes(b); };
        if (fmt == KvFmt::F16) {
            k = (uint16_t*) dev_bytes(bytes(n, false));
            v = (uint16_t*) dev_bytes(bytes(n, false));
            nk = (uint16_t*) dev_bytes(bytes(split, false));
            nv = (uint16_t*) dev_bytes(bytes(split, false));
            far_kv.k = (uint16_t*) alloc_far(bytes(n - split, false));
            far_kv.v = (uint16_t*) alloc_far(bytes(n - split, false));
        } else {
            q8 = {(int8_t*) dev_bytes(bytes(n, false)), (int8_t*) dev_bytes(bytes(n, false)), (uint16_t*) dev_bytes(bytes(n, true)),
                  (uint16_t*) dev_bytes(bytes(n, true))};
            n8 = {(int8_t*) dev_bytes(bytes(split, false)), (int8_t*) dev_bytes(bytes(split, false)),
                  (uint16_t*) dev_bytes(bytes(split, true)), (uint16_t*) dev_bytes(bytes(split, true))};
            far_kv.q8 = {(int8_t*) alloc_far(bytes(n - split, false)), (int8_t*) alloc_far(bytes(n - split, false)),
                      (uint16_t*) alloc_far(bytes(n - split, true)), (uint16_t*) alloc_far(bytes(n - split, true))};
            if (fmt == KvFmt::F4) q8.fp4 = n8.fp4 = far_kv.q8.fp4 = true;
        }
        fill(rng);
    }
    // random cells into both forms
    void fill(std::mt19937& rng) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_int_distribution<int> code(-127, 127);
        const auto put = [&](void* one, void* near_p, void* farp, size_t elem, bool scales, auto gen) {
            const size_t n = bytes(cells, scales) / elem, a = bytes(at, scales) / elem;
            std::vector<uint8_t> h(n * elem);
            for (size_t i = 0; i < n; ++i) gen(h.data() + i * elem);
            ck(cudaMemcpy(one, h.data(), n * elem, cudaMemcpyDefault), "copy");
            if (a > 0) ck(cudaMemcpy(near_p, h.data(), a * elem, cudaMemcpyDefault), "copy");
            if (n > a) ck(cudaMemcpy(farp, h.data() + a * elem, (n - a) * elem, cudaMemcpyDefault), "copy");
        };
        const auto f16 = [&](uint8_t* p) { const uint16_t x = basalt::kernels::f16_from_f32(nd(rng)); std::memcpy(p, &x, 2); };
        const auto i8 = [&](uint8_t* p) { *(int8_t*) p = (int8_t) code(rng); };
        const auto sc = [&](uint8_t* p) {
            const uint16_t x = basalt::kernels::f16_from_f32(0.004f + 0.02f * std::fabs(nd(rng)));
            std::memcpy(p, &x, 2);
        };
        const auto f4c = [&](uint8_t* p) { *p = (uint8_t) rng(); };
        const auto f4s = [&](uint8_t* p) { *p = (uint8_t) (rng() % 0x7f); };
        if (fmt == KvFmt::F16) {
            put(k, nk, far_kv.k, 2, false, f16);
            put(v, nv, far_kv.v, 2, false, f16);
        } else if (fmt == KvFmt::I8) {
            put(q8.k, n8.k, far_kv.q8.k, 1, false, i8);
            put(q8.v, n8.v, far_kv.q8.v, 1, false, i8);
            put(q8.ks, n8.ks, far_kv.q8.ks, 2, true, sc);
            put(q8.vs, n8.vs, far_kv.q8.vs, 2, true, sc);
        } else {
            put(q8.k, n8.k, far_kv.q8.k, 1, false, f4c);
            put(q8.v, n8.v, far_kv.q8.v, 1, false, f4c);
            put(q8.ks, n8.ks, far_kv.q8.ks, 1, true, f4s);
            put(q8.vs, n8.vs, far_kv.q8.vs, 1, true, f4s);
        }
    }
    // the split form's bytes, near then far, equal the one buffer's
    bool same() const {
        const auto eq = [&](const void* one, const void* near_p, const void* farp, bool scales) {
            const size_t n = bytes(cells, scales), a = bytes(at, scales);
            std::vector<uint8_t> x(n), y(n);
            ck(cudaMemcpy(x.data(), one, n, cudaMemcpyDefault), "copy");
            if (a > 0) ck(cudaMemcpy(y.data(), near_p, a, cudaMemcpyDefault), "copy");
            if (n > a) ck(cudaMemcpy(y.data() + a, farp, n - a, cudaMemcpyDefault), "copy");
            return x == y;
        };
        if (fmt == KvFmt::F16) return eq(k, nk, far_kv.k, false) && eq(v, nv, far_kv.v, false);
        return eq(q8.k, n8.k, far_kv.q8.k, false) && eq(q8.v, n8.v, far_kv.q8.v, false) && eq(q8.ks, n8.ks, far_kv.q8.ks, true) &&
               eq(q8.vs, n8.vs, far_kv.q8.vs, true);
    }
};

template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    return h;
}

int fails = 0;
void report(const char* what, bool ok) {
    std::printf("%s: %s\n", what, ok ? "bitwise" : "DIFFERENT");
    if (!ok) ++fails;
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t L = 6000, at = 3001;   // the split inside a 32-cell decode chunk and a 64-cell prompt tile
    const int TP = 300, TB = 2048;
    std::vector<float> q((size_t) TB * NH * HD), qf((size_t) 16 * NH * 2 * HD), kr((size_t) 16 * ROW), vr(kr.size());
    for (auto& x : q) x = 2.0f * nd(rng);
    for (auto& x : qf) x = nd(rng);
    for (auto& x : kr) x = nd(rng);
    for (auto& x : vr) x = nd(rng);
    std::vector<uint16_t> qb(q.size());
    for (size_t i = 0; i < q.size(); ++i) qb[i] = basalt::kernels::bf16_from_f32(q[i]);
    float* d_q = (float*) dev_bytes(q.size() * 4);
    uint16_t* d_qb = (uint16_t*) dev_bytes(qb.size() * 2);
    float *d_qf = (float*) dev_bytes(qf.size() * 4), *d_kr = (float*) dev_bytes(kr.size() * 4), *d_vr = (float*) dev_bytes(vr.size() * 4);
    ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_qb, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_kr, kr.data(), kr.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_vr, vr.data(), vr.size() * 4, cudaMemcpyHostToDevice), "copy");
    std::vector<float> norm(HD, 1.0f);
    float* d_norm = (float*) dev_bytes(HD * 4);
    ck(cudaMemcpy(d_norm, norm.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
    const size_t out_floats = (size_t) TB * NH * HD;
    float *d_o1 = (float*) dev_bytes(out_floats * 4), *d_o2 = (float*) dev_bytes(out_floats * 4);
    float* d_qo = (float*) dev_bytes((size_t) 16 * NH * HD * 4);
    float* d_scr = (float*) dev_bytes(basalt::kernels::gqa_decode_scratch_floats(L, basalt::kernels::kGqaMaxWindow, NH) * 4);
    const size_t split_floats = basalt::kernels::gqa_prompt_split_floats(TP, NH, 8);
    float* d_split = (float*) dev_bytes(split_floats * 4);
    int32_t* d_pos = (int32_t*) dev_bytes(16 * 3 * 4);
    int32_t* d_at = (int32_t*) dev_bytes(2 * 4);
    basalt::kernels::RopeSpec rope;
    rope.rot = 64;
    rope.theta = 1e7f;
    const auto same = [&](size_t floats) {
        const auto a = down(d_o1, floats), b = down(d_o2, floats);
        return std::memcmp(a.data(), b.data(), floats * sizeof(float)) == 0;
    };

    for (const KvFmt fmt : {KvFmt::F16, KvFmt::I8, KvFmt::F4}) {
        const bool int8 = fmt == KvFmt::I8;
        const char* kv = fmt == KvFmt::F16 ? "fp16" : int8 ? "int8" : "nvfp4";
        char what[160];
        {   // the cache writes: rows at cells at - 2 .. at + 2, across the split, far cells in host memory
            Cache c(fmt, L, at, true, rng);
            const int T = 5;
            const int64_t cell0 = at - 2;
            std::vector<int32_t> pos((size_t) T * 3);
            for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = (int32_t) (cell0 + t);
            ck(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "copy");
            basalt::kernels::attn_qk_prepare(d_qf, d_kr, d_vr, d_norm, d_norm, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, c.k, c.v, cell0,
                                             nullptr, 256, true, 0, nullptr, c.q8);
            basalt::kernels::attn_qk_prepare(d_qf, d_kr, d_vr, d_norm, d_norm, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, c.nk, c.nv,
                                             cell0, nullptr, 256, true, 0, nullptr, c.n8, c.far_kv);
            ck(cudaDeviceSynchronize(), "prepare");
            std::snprintf(what, sizeof what, "%s attn_qk_prepare across the split: the two buffers hold the one buffer's bytes", kv);
            report(what, c.same());
        }
        // decode: far cells in host memory
        Cache c(fmt, L, at, true, rng);
        bool ok = true;
        for (int T = 1; T <= basalt::kernels::kGqaMaxWindow; ++T) {
            const int64_t p0 = L - T;
            basalt::kernels::gqa_decode_attn(d_q, c.k, c.v, NH, NKV, p0, T, d_scr, L, d_o1, nullptr, nullptr, c.q8);
            basalt::kernels::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, p0, T, d_scr, L, d_o2, nullptr, nullptr, c.n8, nullptr,
                                             nullptr, c.far_kv);
            ok = ok && same((size_t) T * NH * HD);
        }
        std::snprintf(what, sizeof what, "%s gqa_decode_attn, windows of 1-%d rows, far cells in host memory", kv,
                      basalt::kernels::kGqaMaxWindow);
        report(what, ok);
        {   // a device first cell (a captured window), and a window that ends before the split
            const int32_t a2[2] = {(int32_t) (L - 8), 0};
            ck(cudaMemcpy(d_at, a2, sizeof a2, cudaMemcpyHostToDevice), "copy");
            basalt::kernels::gqa_decode_attn(d_q, c.k, c.v, NH, NKV, L - 8, 8, d_scr, L, d_o1, nullptr, d_at, c.q8);
            basalt::kernels::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, L - 8, 8, d_scr, L, d_o2, nullptr, d_at, c.n8, nullptr, nullptr,
                                             c.far_kv);
            bool ok2 = same((size_t) 8 * NH * HD);
            basalt::kernels::gqa_decode_attn(d_q, c.k, c.v, NH, NKV, at - 40, 3, d_scr, L, d_o1, nullptr, nullptr, c.q8);
            basalt::kernels::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, at - 40, 3, d_scr, L, d_o2, nullptr, nullptr, c.n8, nullptr,
                                             nullptr, c.far_kv);
            ok2 = ok2 && same((size_t) 3 * NH * HD);
            std::snprintf(what, sizeof what, "%s gqa_decode_attn, a device first cell and a window before the split", kv);
            report(what, ok2);
        }
        {   // two segments in one launch: a split cache and a one-buffer one
            basalt::kernels::GqaSeg s1[2], s2[2];
            s1[0].T = s2[0].T = 5;
            s1[0].pos0 = s2[0].pos0 = L - 5;
            s1[1].T = s2[1].T = 7;
            s1[1].pos0 = s2[1].pos0 = 2500;
            s1[0].k_cache = s1[1].k_cache = s2[1].k_cache = c.k;
            s1[0].v_cache = s1[1].v_cache = s2[1].v_cache = c.v;
            s1[0].q8 = s1[1].q8 = s2[1].q8 = c.q8;
            s2[0].k_cache = c.nk;
            s2[0].v_cache = c.nv;
            s2[0].q8 = c.n8;
            s2[0].far_kv = c.far_kv;
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, s1, 2, d_scr, L, d_o1, nullptr);
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, s2, 2, d_scr, L, d_o2, nullptr);
            std::snprintf(what, sizeof what, "%s gqa_decode_attn_segs, a split segment beside a one-buffer one", kv);
            report(what, same((size_t) 12 * NH * HD));
        }
        if (fmt == KvFmt::F16) {
            // Regression: inactive far_kv.q8 populated with fp4=true while far_kv.at == INT64_MAX must still dispatch FP16.
            basalt::kernels::KvFar stale_far{};
            stale_far.at = INT64_MAX;
            stale_far.q8.k = reinterpret_cast<int8_t*>(c.k);
            stale_far.q8.v = reinterpret_cast<int8_t*>(c.v);
            stale_far.q8.ks = c.k;
            stale_far.q8.vs = c.v;
            stale_far.q8.fp4 = true;
            basalt::kernels::gqa_decode_attn(d_q, c.k, c.v, NH, NKV, L - 8, 8, d_scr, L, d_o1, nullptr);
            ck(cudaMemset(d_o2, 0x7f, (size_t) 8 * NH * HD * 4), "poison stale far");
            basalt::kernels::gqa_decode_attn(d_q, c.k, c.v, NH, NKV, L - 8, 8, d_scr, L, d_o2, nullptr, nullptr, {}, nullptr,
                                             nullptr, stale_far);
            report("fp16 gqa_decode_attn ignores populated inactive far_kv.q8 (at=INT64_MAX)", same((size_t) 8 * NH * HD));
        }
        if (fmt == KvFmt::F4) {
            // NVFP4 edge case: all cells in mapped host memory (at == 0, null near ptrs) via both host dispatch and segs_dev
            Cache all_far(KvFmt::F4, L, 0, true, rng);
            const int G = NH / NKV;
            basalt::kernels::AttnBatchMeta* d_meta = (basalt::kernels::AttnBatchMeta*) dev_bytes(sizeof(basalt::kernels::AttnBatchMeta));
            basalt::kernels::AttnSegKv* d_kv = (basalt::kernels::AttnSegKv*) dev_bytes(sizeof(basalt::kernels::AttnSegKv));
            basalt::kernels::AttnSegKv hkv{nullptr, nullptr, {}, all_far.far_kv};
            ck(cudaMemcpy(d_kv, &hkv, sizeof hkv, cudaMemcpyHostToDevice), "copy all-far kv");
            bool ok0_host = true, ok0_dev = true, ok0_cold_cap = true, ok0_stale_near = true;
            // Cold-capture check before any uncaptured DevDecSegs call in this process: ensure_nv4_carveout skips
            // cudaFuncSetAttribute while stream capture is active rather than invalidating the capture.
            {
                const int Tcap = 8;
                basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, L - Tcap, Tcap, d_scr, L, d_o1, nullptr, nullptr,
                                                 all_far.q8);
                ck(cudaDeviceSynchronize(), "sync before cold-cap");
                for (const int ntl : {1, 2}) {
                    const int R = 16 * ntl;
                    basalt::kernels::AttnBatchMeta hmeta{};
                    hmeta.n = 1;
                    hmeta.row0[1] = Tcap;
                    hmeta.tile0[1] = (Tcap * G + R - 1) / R;
                    hmeta.pos0[0] = (int32_t) (L - Tcap);
                    cudaStream_t cap_st = nullptr;
                    ck(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking), "cold-cap stream");
                    ck(cudaMemcpyAsync(d_meta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice, cap_st), "copy cold-cap meta");
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    ck(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeRelaxed), "begin cold-cap");
                    basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, Tcap, hmeta.tile0[1], d_meta, d_kv, 1, true, true,
                                                              d_scr, L, d_o2, cap_st, nullptr, nullptr, ntl);
                    ck(cudaStreamEndCapture(cap_st, &gr), "end cold-cap");
                    ck(cudaGraphInstantiate(&ge, gr, 0), "instantiate cold-cap");
                    cudaGraphDestroy(gr);
                    ck(cudaMemsetAsync(d_o2, 0x7f, (size_t) Tcap * NH * HD * 4, cap_st), "poison cold-cap");
                    ck(cudaGraphLaunch(ge, cap_st), "launch cold-cap");
                    ck(cudaStreamSynchronize(cap_st), "sync cold-cap");
                    ok0_cold_cap = ok0_cold_cap && same((size_t) Tcap * NH * HD);
                    cudaGraphExecDestroy(ge);
                    cudaStreamDestroy(cap_st);
                }
            }
            report("nvfp4 gqa_decode_attn_segs_dev, cold graph capture (at=0, ntl=1,2)", ok0_cold_cap);
            for (const int T : {1, 8, 16}) {
                basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, L - T, T, d_scr, L, d_o1, nullptr, nullptr, all_far.q8);
                ck(cudaMemset(d_o2, 0x7f, (size_t) T * NH * HD * 4), "poison all-far host");
                basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, L - T, T, d_scr, L, d_o2, nullptr, nullptr, {},
                                                 nullptr, nullptr, all_far.far_kv);
                ok0_host = ok0_host && same((size_t) T * NH * HD);
                // Populated inactive near descriptor (misaligned cs, fp4=false) must be ignored when at == 0.
                basalt::kernels::KvInt8 stale_near{};
                stale_near.k = all_far.q8.k;
                stale_near.fp4 = false;
                stale_near.cs = 5;
                ck(cudaMemset(d_o2, 0x7f, (size_t) T * NH * HD * 4), "poison stale near");
                basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, L - T, T, d_scr, L, d_o2, nullptr, nullptr,
                                                 stale_near, nullptr, nullptr, all_far.far_kv);
                ok0_stale_near = ok0_stale_near && same((size_t) T * NH * HD);
                for (const int ntl : {1, 2}) {
                    const int R = 16 * ntl;
                    basalt::kernels::AttnBatchMeta hmeta{};
                    hmeta.n = 1;
                    hmeta.row0[1] = T;
                    hmeta.tile0[1] = (T * G + R - 1) / R;
                    hmeta.pos0[0] = (int32_t) (L - T);
                    ck(cudaMemcpy(d_meta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "copy all-far meta");
                    ck(cudaMemset(d_o2, 0x7f, (size_t) T * NH * HD * 4), "poison all-far dev");
                    basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, T, hmeta.tile0[1], d_meta, d_kv, 1, true, true, d_scr, L,
                                                              d_o2, nullptr, nullptr, nullptr, ntl);
                    ok0_dev = ok0_dev && same((size_t) T * NH * HD);
                }
            }
            cudaFree(d_meta);
            cudaFree(d_kv);
            report("nvfp4 gqa_decode_attn, all cells in host memory (at=0, null near ptrs)", ok0_host);
            report("nvfp4 gqa_decode_attn, all cells in host memory ignores populated inactive near q8", ok0_stale_near);
            report("nvfp4 gqa_decode_attn_segs_dev, all cells in host memory (at=0, null near ptrs), ntl=1,2", ok0_dev);
            // Independently strided (16-byte aligned) near and far NVFP4 buffers
            {
                const int64_t near_cs = (int64_t) (NKV * (HD / 2) * 2 + NKV * (HD / 16) * 2 + 16);   // 1168 B
                const int64_t far_cs = near_cs + 16;                                                  // 1184 B
                const size_t k_row = (size_t) NKV * (HD / 2), s_row = (size_t) NKV * (HD / 16);
                std::vector<uint8_t> ck_all(c.bytes(L, false)), cv_all(c.bytes(L, false)),
                    sk_all(c.bytes(L, true)), sv_all(c.bytes(L, true));
                ck(cudaMemcpy(ck_all.data(), c.q8.k, ck_all.size(), cudaMemcpyDeviceToHost), "strided ck");
                ck(cudaMemcpy(cv_all.data(), c.q8.v, cv_all.size(), cudaMemcpyDeviceToHost), "strided cv");
                ck(cudaMemcpy(sk_all.data(), c.q8.ks, sk_all.size(), cudaMemcpyDeviceToHost), "strided sk");
                ck(cudaMemcpy(sv_all.data(), c.q8.vs, sv_all.size(), cudaMemcpyDeviceToHost), "strided sv");
                std::vector<uint8_t> near_h((size_t) at * (size_t) near_cs, 0xdd);
                std::vector<uint8_t> far_h((size_t) (L - at) * (size_t) far_cs, 0xcc);
                for (int64_t i = 0; i < at; ++i) {
                    uint8_t* p = near_h.data() + (size_t) i * (size_t) near_cs;
                    std::memcpy(p, ck_all.data() + (size_t) i * k_row, k_row);
                    std::memcpy(p + k_row, cv_all.data() + (size_t) i * k_row, k_row);
                    std::memcpy(p + 2 * k_row, sk_all.data() + (size_t) i * s_row, s_row);
                    std::memcpy(p + 2 * k_row + s_row, sv_all.data() + (size_t) i * s_row, s_row);
                }
                for (int64_t i = at; i < L; ++i) {
                    uint8_t* p = far_h.data() + (size_t) (i - at) * (size_t) far_cs;
                    std::memcpy(p, ck_all.data() + (size_t) i * k_row, k_row);
                    std::memcpy(p + k_row, cv_all.data() + (size_t) i * k_row, k_row);
                    std::memcpy(p + 2 * k_row, sk_all.data() + (size_t) i * s_row, s_row);
                    std::memcpy(p + 2 * k_row + s_row, sv_all.data() + (size_t) i * s_row, s_row);
                }
                uint8_t* d_near = (uint8_t*) dev_bytes(near_h.size());
                uint8_t* h_far = (uint8_t*) host_bytes(far_h.size());
                ck(cudaMemcpy(d_near, near_h.data(), near_h.size(), cudaMemcpyHostToDevice), "strided near");
                std::memcpy(h_far, far_h.data(), far_h.size());
                basalt::kernels::KvInt8 n8s{(int8_t*) d_near, (int8_t*) (d_near + k_row), (uint16_t*) (d_near + 2 * k_row),
                                            (uint16_t*) (d_near + 2 * k_row + s_row), true, false, near_cs};
                basalt::kernels::KvFar fs;
                fs.at = at;
                fs.q8 = {(int8_t*) h_far, (int8_t*) (h_far + k_row), (uint16_t*) (h_far + 2 * k_row),
                         (uint16_t*) (h_far + 2 * k_row + s_row), true, false, far_cs};
                bool ok_cs = true;
                for (const int T : {1, 8, 16}) {
                    basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, L - T, T, d_scr, L, d_o1, nullptr, nullptr, c.q8);
                    ck(cudaMemset(d_o2, 0x7f, (size_t) T * NH * HD * 4), "poison strided far");
                    basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, L - T, T, d_scr, L, d_o2, nullptr, nullptr, n8s,
                                                     nullptr, nullptr, fs);
                    ok_cs = ok_cs && same((size_t) T * NH * HD);
                }
                cudaFree(d_near);
                cudaFreeHost(h_far);
                report("nvfp4 gqa_decode_attn, independently strided near/far host memory (cs=1168/1184)", ok_cs);
            }
            continue;   // NVFP4 prompt goes through kv4_to_int8 -> int8 prompt
        }
        // prompt chunks: far cells in device memory (the stage copy)
        Cache p(fmt, L, at, false, rng);
        for (int cfg = 0; cfg < 3; ++cfg) {
            const int T = cfg < 2 ? TP : TB;
            const int64_t p0 = L - T;
            float* sp = cfg == 1 ? d_split : nullptr;
            const size_t sf = cfg == 1 ? split_floats : 0;
            basalt::kernels::gqa_prompt_attn(d_q, p.k, p.v, NH, NKV, p0, T, d_o1, nullptr, p.q8, sp, sf);
            basalt::kernels::gqa_prompt_attn(d_q, p.nk, p.nv, NH, NKV, p0, T, d_o2, nullptr, p.n8, sp, sf, p.far_kv);
            bool okp = same((size_t) T * NH * HD);
            if (int8) {   // the BF16 form
                basalt::kernels::gqa_prompt_attn_bf16(d_qb, NH, NKV, p0, T, (uint16_t*) d_o1, nullptr, p.q8, sp, sf);
                basalt::kernels::gqa_prompt_attn_bf16(d_qb, NH, NKV, p0, T, (uint16_t*) d_o2, nullptr, p.n8, sp, sf, p.far_kv);
                okp = okp && same((size_t) T * NH * HD / 2);
            }
            static const char* shape[3] = {"300 rows", "300 rows split", "2048 rows"};
            std::snprintf(what, sizeof what, "%s gqa_prompt_attn%s, %s, far cells in device memory", kv, int8 ? " (and _bf16)" : "",
                          shape[cfg]);
            report(what, okp);
        }
    }

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        // a decode row and an 8-row window over 128K int8 and fp16 cells, none, half or all of them in host memory
        const int64_t N = 131072;
        float* d_s = (float*) dev_bytes(basalt::kernels::gqa_decode_scratch_floats(N, 8, NH) * 4);
        for (const KvFmt fmt : {KvFmt::I8, KvFmt::F16})
            for (const int64_t split : {N - 1, N / 2, (int64_t) 1}) {   // (about) none, half and all of the cells far
                const bool int8 = fmt == KvFmt::I8;
                Cache b(fmt, N, split, true, rng);
                for (const int T : {1, 8}) {
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    for (int i = 0; i < 3; ++i)
                        basalt::kernels::gqa_decode_attn(d_q, b.nk, b.nv, NH, NKV, N - T, T, d_s, N, d_o2, nullptr, nullptr, b.n8,
                                                         nullptr, nullptr, b.far_kv);
                    cudaEventRecord(e0);
                    const int reps = 20;
                    for (int i = 0; i < reps; ++i)
                        basalt::kernels::gqa_decode_attn(d_q, b.nk, b.nv, NH, NKV, N - T, T, d_s, N, d_o2, nullptr, nullptr, b.n8,
                                                         nullptr, nullptr, b.far_kv);
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    const double us = 1000.0 * ms / reps, far_b = (double) b.bytes(N - b.at, false) * 2 * (int8 ? 1 + 1.0 / 32 : 1);
                    std::printf("bench: %s decode %d row(s) x %lld cells, %lld in host memory: %.1f us (%.1f GB/s of far K/V)\n",
                                int8 ? "int8" : "fp16", T, (long long) N, (long long) (N - b.at), us, far_b / us / 1e3);
                }
            }
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
