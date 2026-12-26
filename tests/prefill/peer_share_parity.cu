// tests/prefill/peer_share_parity.cu - a second card's share of a prompt chunk's experts (prefill::PeerShare) against the
// same experts on the main card's MMQ products and a double-precision CPU reference, at the routed-expert geometry of a
// large MoE (4096 x 2048, six experts a token). Half the experts sit in the second card's memory, half in pinned host
// memory. Checks every row, the rows' independence from how the share cuts its launches, and prints the products' rates
// on each card. Exit 77 without two GPUs.
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core::detail {
void reject_peer_pair_for_test(int a, int b);
}  // namespace basalt::core::detail

namespace {
namespace mmq = basalt::prefill::mmq;

constexpr int N = 4096, FF = 2048, K = 6, E = 48, T = 2048;
constexpr ggml_type kGu = GGML_TYPE_Q2_K, kDown = GGML_TYPE_Q3_K;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Geo {
    size_t gu_row = ggml_row_size(kGu, N), d_row = ggml_row_size(kDown, FF);
    size_t down_off = gu_row * 2 * FF, bytes = down_off + d_row * N, stride = 0;
    Geo() {
        const size_t a = ggml_type_size(kGu), b = ggml_type_size(kDown);
        size_t unit = a;
        while (unit % b != 0) unit += a;
        stride = (bytes + unit - 1) / unit * unit;
    }
};

// gate rows, then up rows, then down: N(0, 0.02) weights quantized by ggml's reference quantizers
std::vector<uint8_t> make_blob(const Geo& g, std::mt19937& rng, std::vector<float>& gu, std::vector<float>& dn) {
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF);
    for (float& v : wgu) v = nd(rng);
    for (float& v : wd) v = nd(rng);
    std::vector<uint8_t> b(g.stride, 0);
    ggml_quantize_chunk(kGu, wgu.data(), b.data(), 0, 2 * FF, N);
    ggml_quantize_chunk(kDown, wd.data(), b.data() + g.down_off, 0, N, FF);
    gu.resize(wgu.size());
    dn.resize(wd.size());
    const auto* tg = ggml_get_type_traits(kGu);
    const auto* td = ggml_get_type_traits(kDown);
    for (int r = 0; r < 2 * FF; ++r) tg->to_float(b.data() + (size_t) r * g.gu_row, gu.data() + (size_t) r * N, N);
    for (int r = 0; r < N; ++r) td->to_float(b.data() + g.down_off + (size_t) r * g.d_row, dn.data() + (size_t) r * FF, FF);
    return b;
}

// silu(gate) * up of split rows
__global__ void k_swiglu(const float* gu, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / FF, k = i - r * FF;
    const float g = gu[r * 2 * FF + k], u = gu[r * 2 * FF + FF + k];
    h[i] = g / (1.f + __expf(-g)) * u;
}
void swiglu(const float* gu, float* h, int64_t rows, void* stream) {
    const int64_t n = rows * FF;
    if (n > 0) k_swiglu<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gu, h, n);
}

struct Routed {
    std::vector<std::vector<int32_t>> pairs;   // [expert] pair = t * K + j
};
Routed route(std::mt19937& rng) {
    Routed r;
    r.pairs.resize(E);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while ((int) pick.size() < K) {
            // skewed: low ids are hot, so some experts span several launches
            const int e = (rng() % 3 == 0) ? (int) (rng() % 4) : (int) (rng() % E);
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int j = 0; j < K; ++j) r.pairs[(size_t) pick[(size_t) j]].push_back(t * K + j);
    }
    return r;
}

// The main card's rows, the experts in launches of `group` experts; `ms` the products' time.
std::vector<float> main_rows(const Geo& g, const std::vector<std::vector<uint8_t>>& blobs, const Routed& rt, const float* dx,
                             double& ms, int64_t& rows_out, int group) {
    std::vector<int32_t> tok, pair, bounds{0};
    for (int e = 0; e < E; ++e) {
        for (int32_t p : rt.pairs[(size_t) e]) {
            tok.push_back(p / K);
            pair.push_back(p);
        }
        bounds.push_back((int32_t) tok.size());
    }
    const int64_t R = (int64_t) tok.size();
    rows_out = R;
    void *w, *xq, *hq, *dtok, *dpair, *dbnd, *ident;
    float *gu, *h, *rows;
    ck(cudaMalloc(&w, g.stride * E), "w");
    for (int e = 0; e < E; ++e) ck(cudaMemcpy((uint8_t*) w + g.stride * e, blobs[(size_t) e].data(), g.bytes, cudaMemcpyHostToDevice), "w up");
    ck(cudaMalloc(&xq, mmq::q8_bytes(R, N)), "xq");
    ck(cudaMalloc(&hq, mmq::q8_bytes(R, FF)), "hq");
    ck(cudaMalloc(&gu, (size_t) R * 2 * FF * 4), "gu");
    ck(cudaMalloc(&h, (size_t) R * FF * 4), "h");
    ck(cudaMalloc(&rows, (size_t) T * K * N * 4), "rows");
    ck(cudaMalloc(&dtok, (size_t) R * 4), "tok");
    ck(cudaMalloc(&dpair, (size_t) R * 4), "pair");
    ck(cudaMalloc(&dbnd, (size_t) (E + 1) * 4), "bounds");
    ck(cudaMalloc(&ident, (size_t) R * 4), "ident");
    cudaMemcpy(dtok, tok.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dpair, pair.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbnd, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice);
    mmq::iota((int32_t*) ident, R, nullptr);
    mmq::Context ctx;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int rep = 0; rep < 3; ++rep) {   // the last one timed
        mmq::quantize(dx, (const int32_t*) dtok, xq, kGu, N, N, R, nullptr);
        cudaEventRecord(a, nullptr);
        mmq::Product p;
        p.type = kGu;
        p.w_rows = 2 * FF;
        p.w_cols = N;
        p.expert_bytes = g.stride;
        p.xq = xq;
        p.ids = (const int32_t*) ident;
        p.total_rows = R;
        p.dst = gu;
        p.ld_dst = 2 * FF;
        auto launches = [&](mmq::Product q) {
            for (int e0 = 0; e0 < E; e0 += group) {
                q.n = std::min(group, E - e0);
                q.bounds = (const int32_t*) dbnd + e0;
                int64_t mr = 0;
                for (int e = e0; e < e0 + q.n; ++e) mr = std::max<int64_t>(mr, (int64_t) rt.pairs[(size_t) e].size());
                q.max_rows = mr;
                mmq::Product r = q;
                r.w = (const uint8_t*) q.w + g.stride * (size_t) e0;
                ctx.run(r, nullptr);
            }
        };
        p.w = w;
        launches(p);
        swiglu(gu, h, R, nullptr);
        mmq::quantize(h, nullptr, hq, kDown, FF, FF, R, nullptr);
        mmq::Product d = p;
        d.w = (uint8_t*) w + g.down_off;
        d.type = kDown;
        d.w_rows = N;
        d.w_cols = FF;
        d.xq = hq;
        d.ids = (const int32_t*) dpair;
        d.dst = rows;
        d.ld_dst = N;
        launches(d);
        cudaEventRecord(b, nullptr);
    }
    ck(cudaDeviceSynchronize(), "main products");
    float t = 0;
    cudaEventElapsedTime(&t, a, b);
    ms = t;
    std::vector<float> out((size_t) T * K * N);
    cudaMemcpy(out.data(), rows, out.size() * 4, cudaMemcpyDeviceToHost);
    for (void* p : {w, xq, hq, (void*) gu, (void*) h, (void*) rows, dtok, dpair, dbnd, ident}) cudaFree(p);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return out;
}

struct Err {
    double max_abs = 0, max_rel = 0;
    int64_t same = 0, n = 0;
};
Err compare(const std::vector<float>& a, const std::vector<float>& b, const Routed& rt) {
    Err r;
    for (int e = 0; e < E; ++e)
        for (int32_t p : rt.pairs[(size_t) e]) {
            const float* x = a.data() + (size_t) p * N;
            const float* y = b.data() + (size_t) p * N;
            double nrm = 0;
            for (int i = 0; i < N; ++i) nrm = std::max(nrm, (double) std::fabs(y[i]));
            for (int i = 0; i < N; ++i) {
                const double d = std::fabs((double) x[i] - (double) y[i]);
                r.max_abs = std::max(r.max_abs, d);
                r.max_rel = std::max(r.max_rel, d / std::max(nrm, 1e-30));
            }
            r.same += std::memcmp(x, y, (size_t) N * 4) == 0;
            ++r.n;
        }
    return r;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("peer_share_parity: needs two GPUs, skipped\n");
        return 77;
    }
    try {
        std::mt19937 rng(7);
        const Geo g;
        std::vector<std::vector<uint8_t>> blobs;
        std::vector<std::vector<float>> wgu(E), wdn(E);
        for (int e = 0; e < E; ++e) blobs.push_back(make_blob(g, rng, wgu[(size_t) e], wdn[(size_t) e]));
        std::vector<float> x((size_t) T * N);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : x) v = nd(rng);
        const Routed rt = route(rng);

        ck(cudaSetDevice(0), "device 0");
        float* dx = nullptr;
        ck(cudaMalloc(&dx, x.size() * 4), "x");
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        {   // gathered rows of a whole quantized layer against quantizing those rows directly: the same bytes
            const int Rg = 1000;
            std::vector<int32_t> ids(Rg);
            for (int i = 0; i < Rg; ++i) ids[(size_t) i] = (int32_t) ((i * 7919) % T);
            int32_t* dids = nullptr;
            void *all = nullptr, *a = nullptr, *b = nullptr;
            ck(cudaMalloc(&dids, Rg * 4), "ids");
            ck(cudaMalloc(&all, mmq::q8_bytes(T, N)), "q8 all");
            ck(cudaMalloc(&a, mmq::q8_bytes(Rg, N)), "q8 a");
            ck(cudaMalloc(&b, mmq::q8_bytes(Rg, N)), "q8 b");
            cudaMemcpy(dids, ids.data(), Rg * 4, cudaMemcpyHostToDevice);
            cudaMemset(a, 0, mmq::q8_bytes(Rg, N));
            cudaMemset(b, 0, mmq::q8_bytes(Rg, N));
            int bad = 0, nt = 0;
            for (ggml_type t : {kGu, kDown, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4,
                                GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0}) {
                ++nt;
                mmq::quantize(dx, nullptr, all, t, N, N, T, nullptr);
                mmq::gather_q8(all, T, dids, a, Rg, N, nullptr);
                mmq::quantize(dx, dids, b, t, N, N, Rg, nullptr);
                ck(cudaDeviceSynchronize(), "gather");
                std::vector<uint8_t> ha(mmq::q8_bytes(Rg, N)), hb(ha.size());
                cudaMemcpy(ha.data(), a, ha.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), b, hb.size(), cudaMemcpyDeviceToHost);
                bad += std::memcmp(ha.data(), hb.data(), ha.size()) != 0;
            }
            std::printf("gather_q8 vs quantize with ids, %d formats, %d rows of %d: %s\n", nt, Rg, T, bad ? "DIFFER" : "bitwise identical");
            if (bad) {
                std::printf("peer_share_parity: FAIL\n");
                return 1;
            }
            for (void* p : {(void*) dids, all, a, b}) cudaFree(p);
        }
        double main_ms = 0;
        int64_t R = 0;
        const std::vector<float> ref = main_rows(g, blobs, rt, dx, main_ms, R, E);
        {   // the main card alone, its launches cut another way: how much the cut moves a row there
            double ms2 = 0;
            int64_t r2 = 0;
            const Err c = compare(main_rows(g, blobs, rt, dx, ms2, r2, 3), ref, rt);
            std::printf("main card MMQ, launches of 3 experts vs all %d: %lld/%lld rows bitwise, max abs %.3g, max rel %.3g\n", E,
                        (long long) c.same, (long long) c.n, c.max_abs, c.max_rel);
        }

        // the second card's copy of the first half; the second half in pinned host memory
        std::vector<uint8_t*> peer_blob(E, nullptr);
        {
            const basalt::core::OnDevice od(1);
            for (int e = 0; e < E / 2; ++e) {
                ck(cudaMalloc(&peer_blob[(size_t) e], g.stride), "peer blob");
                cudaMemcpy(peer_blob[(size_t) e], blobs[(size_t) e].data(), g.bytes, cudaMemcpyHostToDevice);
            }
        }
        for (int e = E / 2; e < E; ++e) {
            ck(cudaHostAlloc((void**) &peer_blob[(size_t) e], g.stride, cudaHostAllocPortable), "host blob");
            std::memcpy(peer_blob[(size_t) e], blobs[(size_t) e].data(), g.bytes);
        }
        std::vector<std::vector<int32_t>> tok(E), pair_idx(E);
        std::vector<basalt::prefill::PeerShare::Expert> ex;
        for (int e = 0; e < E; ++e) {
            for (int32_t p : rt.pairs[(size_t) e]) {
                tok[(size_t) e].push_back(p / K);
                pair_idx[(size_t) e].push_back(p);
            }
            basalt::prefill::PeerShare::Expert q;
            q.blob = peer_blob[(size_t) e];
            q.on_peer = e < E / 2;
            q.tok = tok[(size_t) e].data();
            q.pair = pair_idx[(size_t) e].data();
            q.n = (int) tok[(size_t) e].size();
            ex.push_back(q);
        }
        basalt::prefill::PeerShare::Layer L;
        L.gu_type = kGu;
        L.d_type = kDown;
        L.blob_bytes = g.bytes;
        L.stride = g.stride;
        L.gu_stride = g.stride;
        L.down_off = g.down_off;
        L.d_stride = g.stride;
        L.act = [](const float* gu, float* h, const basalt::prefill::PeerShare::Launch& l, void* stream) {
            swiglu(gu, h, l.rows, stream);
        };

        float* ddst = nullptr;
        ck(cudaMalloc(&ddst, (size_t) T * K * N * 4), "dst");
        cudaStream_t st;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        int fail = 0;
        double peer_ms = 0;
        struct Cut { int experts; int64_t rows; };
        std::vector<float> first;
        for (const Cut c : {Cut{8, 2048}, Cut{3, 700}}) {
            basalt::prefill::PeerShare::Dims d;
            d.n_embd = N;
            d.n_ff = FF;
            d.group_bytes = g.stride * (size_t) c.experts;
            d.act_bytes = mmq::q8_bytes(T, N);
            d.max_tokens = T;
            d.max_rows = (int64_t) T * K;
            d.n_expert = E;
            d.launch_experts = c.experts;
            d.launch_rows = c.rows;
            basalt::prefill::PeerShare share;
            std::string err;
            if (!share.open(0, 1, d, err)) throw std::runtime_error(err);
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            for (int rep = 0; rep < 3; ++rep) {   // the last one timed: the whole share, transport included
                cudaMemsetAsync(ddst, 0, (size_t) T * K * N * 4, st);
                cudaEventRecord(a, st);
                if (!share.run(L, dx, T, ex, ddst, st, err)) throw std::runtime_error(err);
                if (!share.join(st, err)) throw std::runtime_error(err);
                cudaEventRecord(b, st);
            }
            ck(cudaStreamSynchronize(st), "share");
            float t = 0;
            cudaEventElapsedTime(&t, a, b);
            if (c.experts == 8) peer_ms = t;
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            // the share's rows lie expert by expert; put each at its pair
            std::vector<float> block((size_t) T * K * N), got((size_t) T * K * N);
            cudaMemcpy(block.data(), ddst, block.size() * 4, cudaMemcpyDeviceToHost);
            size_t r = 0;
            for (int e = 0; e < E; ++e)
                for (int32_t p : rt.pairs[(size_t) e]) std::memcpy(got.data() + (size_t) p * N, block.data() + N * r++, (size_t) N * 4);
            const Err m = compare(got, ref, rt);
            std::printf("peer share (%d experts, %lld rows a launch) vs main card MMQ: %lld/%lld rows bitwise, max abs %.3g, max rel %.3g\n",
                        c.experts, (long long) c.rows, (long long) m.same, (long long) m.n, m.max_abs, m.max_rel);
            if (m.max_rel > 1e-2) ++fail;
            if (first.empty()) {
                first = got;
            } else {
                const Err s = compare(got, first, rt);
                std::printf("peer share, launches cut two ways: %lld/%lld rows bitwise, max rel %.3g\n", (long long) s.same,
                            (long long) s.n, s.max_rel);
                if (s.max_rel > 1e-2) ++fail;
            }
        }

        // peer-side FP32 weighted-sum reduction + zero-copy peer-resident experts against weighted sum of `first`
        {
            std::vector<float> rw((size_t) T * K);
            std::uniform_real_distribution<float> ud(0.05f, 0.35f);
            for (float& v : rw) v = ud(rng);
            float* dw = nullptr;
            float* dacc = nullptr;
            ck(cudaMalloc(&dw, rw.size() * 4), "rw");
            ck(cudaMalloc(&dacc, (size_t) T * N * 4), "dacc");
            cudaMemcpy(dw, rw.data(), rw.size() * 4, cudaMemcpyHostToDevice);
            basalt::prefill::PeerShare::Dims d;
            d.n_embd = N;
            d.n_ff = FF;
            d.group_bytes = g.stride * 8;
            d.act_bytes = mmq::q8_bytes(T, N);
            d.max_tokens = T;
            d.max_rows = (int64_t) T * K;
            d.n_expert = E;
            d.launch_experts = 8;
            d.launch_rows = 2048;
            basalt::prefill::PeerShare share;
            std::string err;
            if (!share.open(0, 1, d, err)) throw std::runtime_error(err);
            basalt::prefill::PeerShare::Layer Lz = L;
            Lz.zero_copy = (mmq::read_past_bytes(kGu, N) == 0 && mmq::read_past_bytes(kDown, FF) == 0);
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            bool active = false;
            for (int rep = 0; rep < 3; ++rep) {
                cudaMemsetAsync(dacc, 0, (size_t) T * N * 4, st);
                basalt::prefill::PeerShare::Reduce red{dw, (int64_t) T * K, dacc, false};
                cudaEventRecord(a, st);
                if (!share.run(Lz, dx, T, ex, ddst, st, err, &red)) throw std::runtime_error(err);
                if (!share.join(st, err)) throw std::runtime_error(err);
                cudaEventRecord(b, st);
                active = red.active;
            }
            ck(cudaStreamSynchronize(st), "share reduced");
            float red_ms = 0;
            cudaEventElapsedTime(&red_ms, a, b);
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            share.release_reduce();
            std::vector<float> got_acc((size_t) T * N);
            cudaMemcpy(got_acc.data(), dacc, got_acc.size() * 4, cudaMemcpyDeviceToHost);
            double rmax_abs = 0, rmax_rel = 0;
            for (int t = 0; t < T; ++t) {
                double nrm = 0;
                std::vector<double> ref_t(N, 0.0);
                for (int j = 0; j < K; ++j) {
                    const double wt = rw[(size_t) t * K + j];
                    const float* row = first.data() + ((size_t) t * K + j) * N;
                    for (int c = 0; c < N; ++c) ref_t[(size_t) c] += wt * (double) row[c];
                }
                for (int c = 0; c < N; ++c) nrm = std::max(nrm, std::fabs(ref_t[(size_t) c]));
                for (int c = 0; c < N; ++c) {
                    const double df = std::fabs((double) got_acc[(size_t) t * N + c] - ref_t[(size_t) c]);
                    rmax_abs = std::max(rmax_abs, df);
                    rmax_rel = std::max(rmax_rel, df / std::max(nrm, 1e-30));
                }
            }
            std::printf("peer share reduced+zero_copy (active=%d, %.0f us): max abs %.3g, max rel %.3g\n",
                        (int) active, red_ms * 1e3, rmax_abs, rmax_rel);
            if (!active || rmax_rel > 1e-5) ++fail;

            // Duplicate token index within one expert must disable peer-side reduction and fall back cleanly.
            if (E > 0 && tok[0].size() >= 2) {
                std::vector<int32_t> dup_tok = tok[0];
                dup_tok[1] = dup_tok[0];
                std::vector<basalt::prefill::PeerShare::Expert> ex_dup = ex;
                ex_dup[0].tok = dup_tok.data();
                basalt::prefill::PeerShare::Reduce red_dup{dw, (int64_t) T * K, dacc, true};
                if (!share.run(Lz, dx, T, ex_dup, ddst, st, err, &red_dup)) throw std::runtime_error(err);
                if (!share.join(st, err)) throw std::runtime_error(err);
                ck(cudaStreamSynchronize(st), "share dup fallback");
                std::printf("peer share duplicate-tok guard: active=%d (want 0)\n", (int) red_dup.active);
                if (red_dup.active) ++fail;
            }

            // Deep staging ring (stage_bufs > kMaxBufs) with prepare() and an explicit input_ready_event
            // recorded before unrelated work on main_stream.
            {
                basalt::prefill::PeerShare::Dims dd = d;
                dd.stage_bufs = 0;
                basalt::prefill::PeerShare bad_share;
                std::string bad_err;
                if (bad_share.open(0, 1, dd, bad_err) || bad_err.empty()) ++fail;
                dd.stage_bufs = basalt::prefill::PeerShare::kMaxStageBufs + 1;
                bad_err.clear();
                if (bad_share.open(0, 1, dd, bad_err) || bad_err.empty()) ++fail;

                cudaEvent_t ev_ready = nullptr;
                ck(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming), "ev_ready");
                cudaStream_t st_cpu = nullptr;
                ck(cudaStreamCreateWithFlags(&st_cpu, cudaStreamNonBlocking), "st_cpu");
                void* dscratch_q8 = nullptr;
                ck(cudaMalloc(&dscratch_q8, mmq::q8_bytes(T, N)), "dscratch_q8");
                float* h_cpu_in = nullptr;
                constexpr int kCpuSample = 16;
                ck(cudaHostAlloc((void**) &h_cpu_in, (size_t) kCpuSample * N * 4, cudaHostAllocPortable), "h_cpu_in");
                for (int sb : {1, 3, 6}) {
                    dd.stage_bufs = sb;
                    basalt::prefill::PeerShare deep;
                    if (!deep.open(0, 1, dd, err)) throw std::runtime_error(err);
                    if (deep.stage_capacity() != dd.stage_bufs * dd.launch_experts) ++fail;
                    bool deep_active = false;
                    bool cpu_copy_same = true;
                    for (int rep = 0; rep < 2; ++rep) {
                        deep.prepare(Lz, ex);
                        cudaMemsetAsync(dacc, 0, (size_t) T * N * 4, st);
                        ck(cudaEventRecord(ev_ready, st), "record ev_ready");
                        // Enqueue concurrent read-only consumers of dx after ev_ready: shared-expert-style quantize on
                        // st and CPU-expert-style D2H input reads on a separate stream, while PeerShare waits on ev_ready.
                        mmq::quantize(dx, nullptr, dscratch_q8, kGu, N, N, T, st);
                        ck(cudaStreamWaitEvent(st_cpu, ev_ready, 0), "st_cpu wait");
                        ck(cudaMemcpyAsync(h_cpu_in, dx, (size_t) kCpuSample * N * 4, cudaMemcpyDeviceToHost, st_cpu), "cpu D2H");
                        basalt::prefill::PeerShare::Reduce red_deep{dw, (int64_t) T * K, dacc, false};
                        if (!deep.run(Lz, dx, T, ex, ddst, st, err, &red_deep, ev_ready)) throw std::runtime_error(err);
                        if (!deep.join(st, err)) throw std::runtime_error(err);
                        ck(cudaStreamSynchronize(st_cpu), "st_cpu sync");
                        if (std::memcmp(h_cpu_in, x.data(), (size_t) kCpuSample * N * 4) != 0) cpu_copy_same = false;
                        deep_active = red_deep.active;
                    }
                    ck(cudaStreamSynchronize(st), "deep share");
                    deep.release_reduce();
                    std::vector<float> got_deep((size_t) T * N);
                    cudaMemcpy(got_deep.data(), dacc, got_deep.size() * 4, cudaMemcpyDeviceToHost);
                    double dmax_abs = 0, dmax_rel = 0;
                    for (int t = 0; t < T; ++t) {
                        double nrm = 0;
                        for (int c = 0; c < N; ++c) nrm = std::max(nrm, (double) std::fabs(got_acc[(size_t) t * N + c]));
                        for (int c = 0; c < N; ++c) {
                            const double df = std::fabs((double) got_deep[(size_t) t * N + c] - (double) got_acc[(size_t) t * N + c]);
                            dmax_abs = std::max(dmax_abs, df);
                            dmax_rel = std::max(dmax_rel, df / std::max(nrm, 1e-30));
                        }
                    }
                    std::printf("peer share ring (stage_bufs=%d, cap=%d, active=%d, cpu_copy=%s) + input_ready_event: max abs %.3g, max rel %.3g\n",
                                dd.stage_bufs, deep.stage_capacity(), (int) deep_active, cpu_copy_same ? "exact" : "DIFFER", dmax_abs, dmax_rel);
                    if (!deep_active || !cpu_copy_same || dmax_rel > 1e-5) ++fail;
                }
                cudaFreeHost(h_cpu_in);
                cudaFree(dscratch_q8);
                cudaStreamDestroy(st_cpu);
                cudaEventDestroy(ev_ready);
            }

            // Decoupled stage_experts < launch_experts with fused_act + reduce_primary: exercises zero-copy wide
            // launches, fused act_quant, dynamic low-T shrink/extra_stage expansion, release_reduce(), high-T regrow,
            // done_event(), and lazy fallback when !use_reduce or !act_quant.
            {
                basalt::prefill::PeerShare::Dims dd = d;
                dd.launch_experts = 16;
                dd.stage_experts = 4;
                dd.launch_rows = 2048;
                dd.stage_bufs = 2;
                dd.bufs = 3;
                dd.group_bytes = g.stride * (size_t) dd.stage_experts;
                dd.fused_act = true;
                dd.reduce_primary = true;
                basalt::prefill::PeerShare dyn;
                if (!dyn.open(0, 1, dd, err)) throw std::runtime_error(err);
                if (!dyn.done_event() || dyn.stage_capacity() != 8) ++fail;
                basalt::prefill::PeerShare::Layer Lf = Lz;
                Lf.act_quant = [](const float* gu, void* hq, const basalt::prefill::PeerShare::Launch& lv, void* stream) {
                    mmq::swiglu_clamped_quantize(gu, nullptr, hq, kDown, lv.rows, FF, 0.0f, stream, nullptr, true);
                };
                // 1) High-T run with fused act_quant + peer reduction
                dyn.prepare(Lf, ex);
                cudaMemsetAsync(dacc, 0, (size_t) T * N * 4, st);
                basalt::prefill::PeerShare::Reduce red_hi{dw, (int64_t) T * K, dacc, false};
                if (!dyn.run(Lf, dx, T, ex, ddst, st, err, &red_hi)) throw std::runtime_error(err);
                if (!dyn.join(st, err)) throw std::runtime_error(err);
                ck(cudaStreamSynchronize(st), "dyn hi");
                std::vector<float> got_hi((size_t) T * N);
                cudaMemcpy(got_hi.data(), dacc, got_hi.size() * 4, cudaMemcpyDeviceToHost);
                double fmax_rel = 0;
                for (int t = 0; t < T; ++t) {
                    double nrm = 0;
                    for (int c = 0; c < N; ++c) nrm = std::max(nrm, (double) std::fabs(got_acc[(size_t) t * N + c]));
                    for (int c = 0; c < N; ++c) {
                        const double df = std::fabs((double) got_hi[(size_t) t * N + c] - (double) got_acc[(size_t) t * N + c]);
                        fmax_rel = std::max(fmax_rel, df / std::max(nrm, 1e-30));
                    }
                }
                // 2) Low-T transition (T/4) triggers dynamic launch-buffer/d_acc/d_act shrink + extra staging expansion
                const int T_lo = T / 4;
                std::vector<std::vector<int32_t>> tok_lo(E), pair_lo(E);
                std::vector<basalt::prefill::PeerShare::Expert> ex_lo = ex;
                for (int e = 0; e < E; ++e) {
                    for (size_t j = 0; j < tok[(size_t) e].size(); ++j) {
                        if (tok[(size_t) e][j] < T_lo) {
                            tok_lo[(size_t) e].push_back(tok[(size_t) e][j]);
                            pair_lo[(size_t) e].push_back(rt.pairs[(size_t) e][j]);
                        }
                    }
                    ex_lo[(size_t) e].tok = tok_lo[(size_t) e].data();
                    ex_lo[(size_t) e].pair = pair_lo[(size_t) e].data();
                    ex_lo[(size_t) e].n = (int) tok_lo[(size_t) e].size();
                }
                dyn.prepare(Lf, ex_lo);
                cudaMemsetAsync(dacc, 0, (size_t) T_lo * N * 4, st);
                basalt::prefill::PeerShare::Reduce red_lo{dw, (int64_t) T * K, dacc, false};
                if (!dyn.run(Lf, dx, T_lo, ex_lo, ddst, st, err, &red_lo)) throw std::runtime_error(err);
                if (!dyn.join(st, err)) throw std::runtime_error(err);
                // Second low-T layer exercises prepare() with the expanded staging ring
                const int cap_after_lo = dyn.stage_capacity();
                dyn.prepare(Lf, ex_lo);
                cudaMemsetAsync(dacc, 0, (size_t) T_lo * N * 4, st);
                red_lo.active = false;
                if (!dyn.run(Lf, dx, T_lo, ex_lo, ddst, st, err, &red_lo)) throw std::runtime_error(err);
                if (!dyn.join(st, err)) throw std::runtime_error(err);
                ck(cudaStreamSynchronize(st), "dyn lo");
                std::vector<float> got_lo((size_t) T_lo * N);
                cudaMemcpy(got_lo.data(), dacc, got_lo.size() * 4, cudaMemcpyDeviceToHost);
                double lmax_rel = 0;
                for (int t = 0; t < T_lo; ++t) {
                    double nrm = 0;
                    for (int c = 0; c < N; ++c) nrm = std::max(nrm, (double) std::fabs(got_acc[(size_t) t * N + c]));
                    for (int c = 0; c < N; ++c) {
                        const double df = std::fabs((double) got_lo[(size_t) t * N + c] - (double) got_acc[(size_t) t * N + c]);
                        lmax_rel = std::max(lmax_rel, df / std::max(nrm, 1e-30));
                    }
                }
                // 3) release_reduce() + regrow back to high-T + lazy !use_reduce & !act_quant fallbacks
                dyn.release_reduce();
                if (dyn.stage_capacity() != 8) ++fail;
                cudaMemsetAsync(ddst, 0, (size_t) T * K * N * 4, st);
                if (!dyn.run(Lz, dx, T, ex, ddst, st, err)) throw std::runtime_error(err);
                if (!dyn.join(st, err)) throw std::runtime_error(err);
                ck(cudaStreamSynchronize(st), "dyn fallback");
                std::printf("peer share dynamic (16x4, fused_act+reduce_primary, cap_lo=%d, hi_active=%d, lo_active=%d): "
                            "hi max rel %.3g, lo max rel %.3g\n",
                            cap_after_lo, (int) red_hi.active, (int) red_lo.active, fmax_rel, lmax_rel);
                if (!red_hi.active || !red_lo.active || cap_after_lo < 8 || fmax_rel > 2e-3 || lmax_rel > 2e-3) ++fail;

                // 4) Delayed worker in prepare() + fast-path run() growth + explicit peer_reserve_bytes enforcement:
                // Hold a modest peer hog above a high peer_reserve_bytes so warm-up allocates d_acc without growing
                // extra stage buffers; then prepare() with a delayed Layer::stage callback, free the hog while the
                // worker is inside stage_group(), and run() so ensure_extra_stage() grows while launch/act/reduce hit
                // their fast paths, stopping strictly above peer_reserve_bytes.
                {
                    basalt::prefill::PeerShare::Dims dr = d;
                    dr.max_tokens = T_lo;
                    dr.max_rows = (int64_t) T * K;
                    dr.act_bytes = mmq::q8_bytes(T_lo, N);
                    dr.launch_experts = 4;
                    dr.stage_experts = 4;
                    dr.launch_rows = 1024;
                    dr.stage_bufs = 2;
                    dr.bufs = 3;
                    dr.group_bytes = g.stride * 4;
                    dr.fused_act = true;
                    dr.reduce_primary = true;
                    const size_t open_b = (size_t) basalt::prefill::PeerShare::peer_bytes(dr);
                    const size_t acc_lo_b = (size_t) T_lo * (size_t) N * 4;
                    const size_t wp_b = (size_t) (3 * mmq::kGatherGroupMax) * sizeof(void*);
                    const size_t one_sb =
                        (size_t) basalt::core::cuda_malloc_bytes(dr.group_bytes) +
                        (size_t) basalt::core::cuda_malloc_bytes(wp_b);
                    const size_t hog_b = 2 * one_sb + (48ull << 20);
                    size_t free1 = 0, total1 = 0;
                    {
                        const basalt::core::OnDevice op(1);
                        ck(cudaMemGetInfo(&free1, &total1), "meminfo peer reserve");
                    }
                    if (free1 > open_b + hog_b + acc_lo_b + one_sb + (128ull << 20)) {
                        void* hog = nullptr;
                        {
                            const basalt::core::OnDevice op(1);
                            ck(cudaMalloc(&hog, hog_b), "peer hog");
                            ck(cudaMemGetInfo(&free1, &total1), "meminfo after hog");
                        }
                        // Leave 48 MiB above peer_reserve_bytes after open+d_acc so warm-up reduces cleanly and keeps
                        // free >= peer_reserve_bytes across lazy MMQ fixup pool allocations, while extra staging waits
                        // for the hog to be freed (needs 48 MiB headroom + one_sb).
                        dr.peer_reserve_bytes = free1 - open_b - acc_lo_b - (48ull << 20);
                        basalt::prefill::PeerShare dyn_race;
                        if (!dyn_race.open(0, 1, dr, err)) {
                            const basalt::core::OnDevice op(1);
                            cudaFree(hog);
                            throw std::runtime_error(err);
                        }
                        // Warm-up run allocates d_acc while hog holds free VRAM below peer_reserve + headroom + one_sb.
                        cudaMemsetAsync(dacc, 0, acc_lo_b, st);
                        basalt::prefill::PeerShare::Reduce red_w{dw, (int64_t) T * K, dacc, false};
                        if (!dyn_race.run(Lf, dx, T_lo, ex_lo, ddst, st, err, &red_w)) throw std::runtime_error(err);
                        if (!dyn_race.join(st, err)) throw std::runtime_error(err);
                        ck(cudaStreamSynchronize(st), "race warmup");
                        const int cap_before = dyn_race.stage_capacity();
                        const int cap_est_before = dyn_race.stage_capacity(T_lo);
                        size_t free_warm = 0;
                        {
                            const basalt::core::OnDevice op(1);
                            ck(cudaMemGetInfo(&free_warm, &total1), "meminfo after warmup");
                        }

                        std::atomic<bool> worker_entered{false};
                        std::atomic<int> stage_calls{0};
                        basalt::prefill::PeerShare::Layer L_delayed = Lf;
                        L_delayed.zero_copy = false;
                        L_delayed.stage = [&](const std::vector<std::pair<const uint8_t*, bool>>& blobs,
                                              uint8_t* stage_buf, void* stream) {
                            const int idx = stage_calls.fetch_add(1, std::memory_order_relaxed);
                            if (idx == 0) worker_entered.store(true, std::memory_order_release);
                            if (idx < 2) std::this_thread::sleep_for(std::chrono::milliseconds(40));
                            for (size_t i = 0; i < blobs.size(); ++i)
                                cudaMemcpyAsync(stage_buf + g.stride * i, blobs[i].first, g.bytes,
                                                blobs[i].second ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
                                                (cudaStream_t) stream);
                        };
                        dyn_race.prepare(L_delayed, ex_lo);
                        const auto t_wait0 = std::chrono::steady_clock::now();
                        while (!worker_entered.load(std::memory_order_acquire) &&
                               std::chrono::steady_clock::now() - t_wait0 < std::chrono::seconds(2))
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        const bool saw_worker = worker_entered.load(std::memory_order_acquire);
                        {
                            const basalt::core::OnDevice op(1);
                            ck(cudaFree(hog), "free peer hog");
                            hog = nullptr;
                        }
                        cudaMemsetAsync(dacc, 0, acc_lo_b, st);
                        basalt::prefill::PeerShare::Reduce red_r{dw, (int64_t) T * K, dacc, false};
                        if (!dyn_race.run(L_delayed, dx, T_lo, ex_lo, ddst, st, err, &red_r))
                            throw std::runtime_error(err);
                        if (!dyn_race.join(st, err)) throw std::runtime_error(err);
                        ck(cudaStreamSynchronize(st), "race growth");
                        const int cap_after = dyn_race.stage_capacity();
                        size_t free_after = 0;
                        {
                            const basalt::core::OnDevice op(1);
                            ck(cudaMemGetInfo(&free_after, &total1), "meminfo after growth");
                        }
                        dyn_race.release_reduce();
                        std::vector<float> got_r((size_t) T_lo * N);
                        cudaMemcpy(got_r.data(), dacc, got_r.size() * 4, cudaMemcpyDeviceToHost);
                        double r_rel = 0;
                        for (int t = 0; t < T_lo; ++t) {
                            double nrm = 0;
                            for (int c = 0; c < N; ++c)
                                nrm = std::max(nrm, (double) std::fabs(got_acc[(size_t) t * N + c]));
                            for (int c = 0; c < N; ++c) {
                                const double df = std::fabs((double) got_r[(size_t) t * N + c] -
                                                            (double) got_acc[(size_t) t * N + c]);
                                r_rel = std::max(r_rel, df / std::max(nrm, 1e-30));
                            }
                        }
                        const bool reserve_kept = free_warm >= dr.peer_reserve_bytes && free_after >= dr.peer_reserve_bytes;
                        std::printf("peer share delayed-worker growth + reserve (worker=%d, cap %d->%d [est0=%d], "
                                    "free_warm=%.0f free_after=%.0f MiB >= res=%.0f MiB [%d]): max rel %.3g\n",
                                    (int) saw_worker, cap_before, cap_after, cap_est_before,
                                    (double) free_warm / 1048576.0, (double) free_after / 1048576.0,
                                    (double) dr.peer_reserve_bytes / 1048576.0, (int) reserve_kept, r_rel);
                        if (!saw_worker || !red_w.active || !red_r.active || cap_before != 8 || cap_est_before != 8 ||
                            cap_after <= 8 || cap_after >= 36 || !reserve_kept || r_rel > 2e-3)
                            ++fail;
                    }
                }

                // 5) Small chunk grows optional staging, then prepare() + run() at a larger chunk WITHOUT
                // release_reduce() in between: optional staging must be reclaimed before regrowing launch/act/reduce
                // buffers so parity holds, final capacity stays within the budget derived from free VRAM at open(),
                // and GPU 1 free VRAM stays >= peer_reserve_bytes. Run on both native P2P and rejected-pair fallback.
                auto run_prepared_regrow = [&](const char* tag) {
                    basalt::prefill::PeerShare::Dims dg = d;
                    dg.launch_experts = 16;
                    dg.stage_experts = 4;
                    dg.launch_rows = 2048;
                    dg.stage_bufs = 2;
                    dg.bufs = 3;
                    dg.group_bytes = g.stride * 4;
                    dg.fused_act = true;
                    dg.reduce_primary = true;
                    const int base_cap = dg.stage_bufs * dg.stage_experts;
                    const size_t open_b = (size_t) basalt::prefill::PeerShare::peer_bytes(dg);
                    const size_t acc_hi_b = (size_t) T * (size_t) N * 4;
                    const size_t acc_lo_b = (size_t) T_lo * (size_t) N * 4;
                    const size_t wp_b = (size_t) (3 * mmq::kGatherGroupMax) * sizeof(void*);
                    const size_t one_sb_need =
                        basalt::core::cuda_malloc_bytes(dg.group_bytes) + basalt::core::cuda_malloc_bytes(wp_b);
                    size_t free1 = 0, total1 = 0;
                    {
                        const basalt::core::OnDevice op(1);
                        ck(cudaMemGetInfo(&free1, &total1), "meminfo prepared regrow");
                    }
                    if (free1 <= open_b + acc_hi_b + (224ull << 20)) return;
                    // Leave 96 MiB above peer_bytes + acc_hi (48 MiB extra-stage headroom + 48 MiB slack) so both
                    // small and regrown chunks stay strictly above peer_reserve_bytes even across lazy MMQ fixup
                    // pool allocations while T_lo still expands optional staging above cap_hi.
                    dg.peer_reserve_bytes = free1 - open_b - acc_hi_b - (96ull << 20);
                    basalt::prefill::PeerShare dyn_rg;
                    if (!dyn_rg.open(0, 1, dg, err)) throw std::runtime_error(err);
                    size_t free_open = 0;
                    {
                        const basalt::core::OnDevice op(1);
                        ck(cudaMemGetInfo(&free_open, &total1), "meminfo after open");
                    }
                    // Derive the exact upper bound on extra stage buffers that can fit at full T above reserve + 48 MiB.
                    auto gran = [](size_t b) { return (size_t) basalt::core::cuda_malloc_bytes(b); };
                    const size_t lb_2048 = gran(mmq::q8_bytes(2048, N)) + gran((size_t) 2048 * N * 4) +
                                           gran((size_t) 2048 * FF * 2 * 4) + gran(mmq::q8_bytes(2048, FF));
                    const size_t lb_1024 = gran(mmq::q8_bytes(1024, N)) + gran((size_t) 1024 * N * 4) +
                                           gran((size_t) 1024 * FF * 2 * 4) + gran(mmq::q8_bytes(1024, FF));
                    const size_t extra_keep = dg.peer_reserve_bytes + (48ull << 20);
                    const size_t reduce_keep = dg.peer_reserve_bytes + (32ull << 20);
                    const size_t step_save = free_open < acc_hi_b + reduce_keep ? (lb_2048 - lb_1024) : 0;
                    const size_t pool_hi = free_open + step_save + (4ull << 20);
                    const size_t avail_hi = pool_hi > acc_hi_b + extra_keep ? (pool_hi - acc_hi_b - extra_keep) : 0;
                    const int max_extra = basalt::prefill::PeerShare::kMaxStageBufs - dg.stage_bufs;
                    const int cap_hi_max =
                        base_cap + (int) std::min<size_t>(avail_hi / one_sb_need, (size_t) max_extra) * dg.stage_experts;

                    // Small chunk shrinks d_act/launch_bufs/d_acc and grows optional staging strictly above reserve.
                    dyn_rg.prepare(Lf, ex_lo);
                    cudaMemsetAsync(dacc, 0, acc_lo_b, st);
                    basalt::prefill::PeerShare::Reduce red_s{dw, (int64_t) T * K, dacc, false};
                    if (!dyn_rg.run(Lf, dx, T_lo, ex_lo, ddst, st, err, &red_s)) throw std::runtime_error(err);
                    if (!dyn_rg.join(st, err)) throw std::runtime_error(err);
                    ck(cudaStreamSynchronize(st), "prepared regrow small");
                    const int cap_lo_rg = dyn_rg.stage_capacity();
                    size_t free_lo_rg = 0;
                    {
                        const basalt::core::OnDevice op(1);
                        ck(cudaMemGetInfo(&free_lo_rg, &total1), "meminfo after small");
                    }
                    // Immediately prepare and run full T chunk with NO release_reduce() in between.
                    dyn_rg.prepare(Lf, ex);
                    cudaMemsetAsync(dacc, 0, acc_hi_b, st);
                    basalt::prefill::PeerShare::Reduce red_b{dw, (int64_t) T * K, dacc, false};
                    if (!dyn_rg.run(Lf, dx, T, ex, ddst, st, err, &red_b)) throw std::runtime_error(err);
                    if (!dyn_rg.join(st, err)) throw std::runtime_error(err);
                    ck(cudaStreamSynchronize(st), "prepared regrow large");
                    const int cap_hi_rg = dyn_rg.stage_capacity();
                    size_t free_hi_rg = 0;
                    {
                        const basalt::core::OnDevice op(1);
                        ck(cudaMemGetInfo(&free_hi_rg, &total1), "meminfo after large");
                    }
                    dyn_rg.release_reduce();
                    std::vector<float> got_rg((size_t) T * N);
                    cudaMemcpy(got_rg.data(), dacc, got_rg.size() * 4, cudaMemcpyDeviceToHost);
                    double rg_rel = 0;
                    for (int t = 0; t < T; ++t) {
                        double nrm = 0;
                        for (int c = 0; c < N; ++c) nrm = std::max(nrm, (double) std::fabs(got_acc[(size_t) t * N + c]));
                        for (int c = 0; c < N; ++c) {
                            const double df = std::fabs((double) got_rg[(size_t) t * N + c] -
                                                        (double) got_acc[(size_t) t * N + c]);
                            rg_rel = std::max(rg_rel, df / std::max(nrm, 1e-30));
                        }
                    }
                    const bool lo_ok = free_lo_rg >= dg.peer_reserve_bytes;
                    const bool hi_ok = free_hi_rg >= dg.peer_reserve_bytes;
                    std::printf("peer share prepared regrowth [%s] (p2p=%d, cap %d->%d <= max=%d, free0=%.0f open=%.0f "
                                "lo=%.0f [%d] hi=%.0f >= res=%.0f MiB [%d], active=%d/%d): max rel %.3g\n",
                                tag, (int) dyn_rg.p2p_active(), cap_lo_rg, cap_hi_rg, cap_hi_max,
                                (double) free1 / 1048576.0, (double) free_open / 1048576.0,
                                (double) free_lo_rg / 1048576.0, (int) lo_ok, (double) free_hi_rg / 1048576.0,
                                (double) dg.peer_reserve_bytes / 1048576.0, (int) hi_ok, (int) red_s.active,
                                (int) red_b.active, rg_rel);
                    if (!red_s.active || !red_b.active || cap_lo_rg <= base_cap || cap_hi_rg < base_cap ||
                        cap_hi_rg > cap_hi_max || cap_hi_rg >= cap_lo_rg || !lo_ok || !hi_ok || rg_rel > 2e-3)
                        ++fail;
                };
                run_prepared_regrow("p2p");

                // A peer pair rejected by card_link's integrity probe must not be re-enabled by PeerShare::open() and
                // must complete raw, reduced, and prepared-regrowth runs accurately on the mapped-host fallback.
                {
                    int driver_can = 0;
                    (void) cudaDeviceCanAccessPeer(&driver_can, 0, 1);
                    (void) cudaGetLastError();
                    basalt::core::detail::reject_peer_pair_for_test(0, 1);
                    const bool query_rejected =
                        !basalt::core::can_access_peer(0, 1) && !basalt::core::can_access_peer(1, 0);
                    basalt::prefill::PeerShare rej;
                    if (!rej.open(0, 1, d, err)) throw std::runtime_error(err);
                    const bool p2p_off = !rej.p2p_active();
                    bool stayed_disabled = true;
                    if (driver_can) {
                        const basalt::core::OnDevice od(0);
                        // A buggy open() that re-enables peer access makes this return cudaErrorPeerAccessAlreadyEnabled.
                        const cudaError_t en_err = cudaDeviceEnablePeerAccess(1, 0);
                        stayed_disabled = (en_err == cudaSuccess);
                        if (en_err == cudaSuccess) {
                            ck(cudaDeviceDisablePeerAccess(1), "re-disable peer access");
                        } else {
                            (void) cudaGetLastError();
                        }
                    }

                    // Non-reduced mapped-host fallback (dxq -> hxq -> d_act)
                    cudaMemsetAsync(ddst, 0, (size_t) T * K * N * 4, st);
                    if (!rej.run(L, dx, T, ex, ddst, st, err)) throw std::runtime_error(err);
                    if (!rej.join(st, err)) throw std::runtime_error(err);
                    ck(cudaStreamSynchronize(st), "rejected fallback raw");
                    std::vector<float> block_rej((size_t) T * K * N), got_rej((size_t) T * K * N);
                    cudaMemcpy(block_rej.data(), ddst, block_rej.size() * 4, cudaMemcpyDeviceToHost);
                    size_t rr = 0;
                    for (int e = 0; e < E; ++e)
                        for (int32_t p : rt.pairs[(size_t) e])
                            std::memcpy(got_rej.data() + (size_t) p * N, block_rej.data() + N * rr++, (size_t) N * 4);
                    const Err er_raw = compare(got_rej, first, rt);

                    // Reduced mapped-host fallback (w_main -> hw -> w_dev and dxq -> hxq -> d_act)
                    cudaMemsetAsync(dacc, 0, (size_t) T * N * 4, st);
                    basalt::prefill::PeerShare::Reduce red_rej{dw, (int64_t) T * K, dacc, false};
                    if (!rej.run(Lz, dx, T, ex, ddst, st, err, &red_rej)) throw std::runtime_error(err);
                    if (!rej.join(st, err)) throw std::runtime_error(err);
                    ck(cudaStreamSynchronize(st), "rejected fallback reduced");
                    rej.release_reduce();
                    std::vector<float> got_rej_acc((size_t) T * N);
                    cudaMemcpy(got_rej_acc.data(), dacc, got_rej_acc.size() * 4, cudaMemcpyDeviceToHost);
                    double rej_red_rel = 0;
                    for (int t = 0; t < T; ++t) {
                        double nrm = 0;
                        for (int c = 0; c < N; ++c) nrm = std::max(nrm, (double) std::fabs(got_acc[(size_t) t * N + c]));
                        for (int c = 0; c < N; ++c) {
                            const double df = std::fabs((double) got_rej_acc[(size_t) t * N + c] -
                                                        (double) got_acc[(size_t) t * N + c]);
                            rej_red_rel = std::max(rej_red_rel, df / std::max(nrm, 1e-30));
                        }
                    }
                    std::printf("peer share rejected-pair fallback (driver_can=%d, query_rej=%d, p2p=%d, "
                                "stayed_disabled=%d, active=%d): raw %lld/%lld bitwise (max rel %.3g), red max rel %.3g\n",
                                driver_can, (int) query_rejected, (int) rej.p2p_active(), (int) stayed_disabled,
                                (int) red_rej.active, (long long) er_raw.same, (long long) er_raw.n, er_raw.max_rel,
                                rej_red_rel);
                    if (!query_rejected || !p2p_off || !stayed_disabled || !red_rej.active || er_raw.max_rel > 1e-2 ||
                        rej_red_rel > 1e-5)
                        ++fail;
                    run_prepared_regrow("fallback");
                }
            }
            // Preallocated fixed `Dims::reduce_tokens`: peer_bytes match, release_reduce keeps d_acc, raw+red parity.
            {
                basalt::prefill::PeerShare::Dims df = d;
                df.reduce_tokens = T;
                const uint64_t delta = basalt::prefill::PeerShare::peer_bytes(df) - basalt::prefill::PeerShare::peer_bytes(d);
                basalt::prefill::PeerShare fixed_sh, bad_f;
                std::string ferr;
                if (delta != basalt::core::cuda_malloc_bytes((size_t) T * (size_t) N * 4) ||
                    !fixed_sh.open(0, 1, df, ferr)) ++fail;
                else {
                    fixed_sh.release_reduce();
                    cudaMemsetAsync(dacc, 0, (size_t) T * N * 4, st);
                    basalt::prefill::PeerShare::Reduce rf{dw, (int64_t) T * K, dacc, false};
                    if (!fixed_sh.can_reduce(T) || !fixed_sh.run(Lz, dx, T, ex, ddst, st, ferr, &rf) ||
                        !fixed_sh.join(st, ferr) || !rf.active) ++fail;
                    cudaMemsetAsync(ddst, 0, (size_t) T * K * N * 4, st);
                    if (!fixed_sh.run(Lz, dx, T, ex, ddst, st, ferr, nullptr) || !fixed_sh.join(st, ferr)) ++fail;
                    ck(cudaStreamSynchronize(st), "fixed reduce");
                    std::vector<float> got_f((size_t) T * N), blk((size_t) T * K * N), got_raw((size_t) T * K * N);
                    cudaMemcpy(got_f.data(), dacc, got_f.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(blk.data(), ddst, blk.size() * 4, cudaMemcpyDeviceToHost);
                    size_t rr = 0;
                    for (int e = 0; e < E; ++e)
                        for (int32_t p : rt.pairs[(size_t) e])
                            std::memcpy(got_raw.data() + (size_t) p * N, blk.data() + N * rr++, (size_t) N * 4);
                    const bool red_eq = std::memcmp(got_f.data(), got_acc.data(), got_f.size() * 4) == 0;
                    const Err raw_e = compare(got_raw, first, rt);
                    std::printf("peer share fixed reduce_tokens: red_eq=%d raw_max_rel=%.3g\n", (int) red_eq, raw_e.max_rel);
                    if (!red_eq || raw_e.max_rel > 1e-2) ++fail;
                }
                df.reduce_primary = true;
                if (bad_f.open(0, 1, df, ferr)) ++fail;
            }
            cudaFree(dw);
            cudaFree(dacc);
        }

        // a double-precision reference on a sample of rows (FP32 activations, ggml's dequantized weights)
        double worst = 0;
        for (int e = 0; e < E; e += 5)
            for (size_t i = 0; i < rt.pairs[(size_t) e].size(); i += 97) {
                const int32_t p = rt.pairs[(size_t) e][i];
                const float* xr = x.data() + (size_t) (p / K) * N;
                std::vector<double> hh(FF);
                for (int k = 0; k < FF; ++k) {
                    double gg = 0, uu = 0;
                    for (int c = 0; c < N; ++c) {
                        gg += (double) wgu[(size_t) e][(size_t) k * N + c] * xr[c];
                        uu += (double) wgu[(size_t) e][(size_t) (FF + k) * N + c] * xr[c];
                    }
                    hh[(size_t) k] = gg / (1.0 + std::exp(-gg)) * uu;
                }
                double nrm = 0, dmax = 0;
                std::vector<double> o(N);
                for (int r = 0; r < N; ++r) {
                    double s = 0;
                    for (int k = 0; k < FF; ++k) s += (double) wdn[(size_t) e][(size_t) r * FF + k] * hh[(size_t) k];
                    o[(size_t) r] = s;
                    nrm = std::max(nrm, std::fabs(s));
                }
                for (int r = 0; r < N; ++r) dmax = std::max(dmax, std::fabs(o[(size_t) r] - (double) first[(size_t) p * N + r]));
                worst = std::max(worst, dmax / nrm);
            }
        std::printf("peer share vs double-precision reference (q8_1 activations against FP32): max rel %.3g\n", worst);
        if (worst > 0.05) ++fail;

        // the products' rates: main card products alone; the second card's whole share (copies in and out included)
        const double macs = (double) R * 3.0 * N * FF;
        const basalt::core::DeviceRates r0 = basalt::core::device_rates(0), r1 = basalt::core::device_rates(1);
        std::printf("main card products: %.0f us for %lld rows, %.1f TFLOP/s, %.0f MACs per SM-cycle\n", main_ms * 1e3,
                    (long long) R, 2 * macs / (main_ms * 1e-3) / 1e12, r0.sm_hz > 0 ? macs / (main_ms * 1e-3) / r0.sm_hz : 0.0);
        std::printf("second card share: %.0f us for %lld rows, %.1f TFLOP/s, %.0f MACs per SM-cycle (transport included)\n",
                    peer_ms * 1e3, (long long) R, 2 * macs / (peer_ms * 1e-3) / 1e12,
                    r1.sm_hz > 0 ? macs / (peer_ms * 1e-3) / r1.sm_hz : 0.0);
        std::printf("links: main %.1f GB/s, second %.1f GB/s (driver facts)\n", r0.link_bytes / 1e9, r1.link_bytes / 1e9);
        if (fail) {
            std::printf("peer_share_parity: FAIL\n");
            return 1;
        }
        std::printf("peer_share_parity: ok\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("peer_share_parity: error: %s\n", e.what());
        return 1;
    }
}
