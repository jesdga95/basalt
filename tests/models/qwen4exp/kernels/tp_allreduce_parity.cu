// tests/models/qwen4exp/kernels/tp_allreduce_parity.cu - tensor mode's two-card all-reduces against the CPU.
//
//     build/tp_allreduce_parity [--bench]
//
// Over every link the pair has (host memory always, P2P when CUDA reports peer access both ways), and with both ranks
// on GPU 0 in the P2P layout (every mailbox in VRAM, no peer access needed; runs on one card too):
// - tp_allreduce_f32 (decode): rows of 2,048 at T 1 to 9, 16, 17, 64 and past the inbox (pieces).  Each rank's output
//   must equal rank 0's partial plus rank 1's in float (one rounding) bit for bit, on both ranks.
// - the same over host memory for 1 to 8 rows, whose words carry their own tag: 300 sums of mixed widths with either rank
//   late, and NaNs, signed zeros, infinities and subnormals facing each other, bit for bit as the kernel with a flag sums
//   them, a row's bits the same at every width and place; both again with the ranks on the other cards.  Queued sums in a
//   graph, launched as a decode window launches them, end with the host's sums.  A rank alone with some of the peer's
//   words missing reports the failure, and a block without one of its words stores nothing; a rank alone for a whole
//   window gives up at the time limit, not before, and ends in time.  The sums are right again after each reset.
// - the sliced prompt all-reduce (tp_sliced_*): 300 to 9,000 rows of 2,048, with and without a per-slice producer.
//   Each rank's BF16 rows must equal the BF16 rounding of that float sum bit for bit, on both ranks, at every row
//   count and slice count (so a row's bits do not depend on the call's rows or its place in them).
// - the packed prompt all-reduce (tp_packed_*), the same calls: each rank's BF16 rows must equal, bit for bit, the BF16
//   rounding of the float sum of the two partials' rows as a CPU codes them (tp_rows.hpp), on both ranks; the coded sums'
//   error against the exact ones is printed.
// - the prompt exchange (tp_allreduce_f32_met) on the packed prompt pair: the same sums bit for bit, and with either
//   rank's host late by more than a kernel's wait (it pins and frees host memory first, as a first-use load does) no
//   wait times out: the other rank waits on the host.
// - stress: 2,000 back-to-back all-reduces of mixed sizes with random spin delays on either rank before each one,
//   decode and prompt calls interleaved, a prompt exchange after each prompt call (250 prompt calls, each with its
//   exchange, with both ranks on one card).
// - abort and reset: the host raises the abort word while rank 0 waits alone in a decode all-reduce (9 rows, and 8), and
//   while its host thread waits alone in a sliced one or before a prompt exchange; a decode all-reduce rank 1 never joins
//   times out on its own.  Each time the pair reports the failure, tp_sync_recover resets it, and 100 all-reduces of mixed
//   sizes are correct after.
// - the shared primitives (a third pair, its FP32 all-gather area allocated): tp_allmax_f32; the distributed LM head
//   (tp_head_push / tp_head_finish: greedy, per-slice top-k and full logits, contiguous halves and striped 128-row
//   blocks, T up to TpSync::kHeadMaxT); the FP32 all-gather sliced all-reduce; over P2P the BF16 and Q8_0 sliced
//   all-reduces (with and without a second partial) and the sequence-parallel exchange (reduce and gather only), each
//   against a CPU coding of the same partials bit for bit; and the BF16-output sliced all-reduce interleaved with them.
// The two links must give the same bits (both are checked against the same reference).
//
// --bench-decode: just the two-card in-place decode graph benchmark.
// --bench: per link of the pair, µs per decode all-reduce at T 1 to 9, 32 and 64 (graph replays), µs per prompt
// exchange with and without the hosts' meeting, GB/s of the sliced and packed all-reduces
// at 8,192 rows (each rank's bytes on the link) and of plain copies of the same bytes both ways at once (into the
// peer's VRAM over P2P, out to and in from pinned host memory over host memory): the rate the link gives the sliced
// all-reduce.
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_rows.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int N = 2048;
int g_dev[2] = {0, 1};   // the CUDA device of each rank

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

uint16_t bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// partials with a wide spread of magnitudes and signs, so the sums exercise rounding (and some cancel exactly)
std::vector<float> partial(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ex(-12, 6);
    std::vector<float> v(n);
    for (auto& x : v) x = std::ldexp(nd(rng), ex(rng));
    return v;
}

__global__ void spin_kernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}

struct Pair {
    TpSync dec[2];
    TpSync pf[2];
    TpSync pk[2];     // the packed prompt pair
    TpSync pf32[2];   // the prompt pair with the FP32 all-gather area (the packed and sequence-parallel variants)
    TpLink link;
    const char* name = "";
    cudaStream_t s[2] = {nullptr, nullptr};
    int max_rows = 9000;
    bool open(TpLink l, std::string& err) {
        link = l;
        if (!tp_sync_alloc(dec, g_dev[0], g_dev[1], 64 * N, 0, l, err, false, false, false, /*lines=*/true)) return false;
        if (!tp_sync_alloc(pf, g_dev[0], g_dev[1], 1 << 20, (int64_t) max_rows * N, l, err)) return false;
        if (!tp_sync_alloc(pk, g_dev[0], g_dev[1], 4096, (int64_t) max_rows * N, l, err, false, true)) return false;
        if (!tp_sync_alloc(pf32, g_dev[0], g_dev[1], 4096, (int64_t) max_rows * N, l, err, true)) return false;
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(g_dev[r]));
            CK(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking));
        }
        return true;
    }
    void close() {
        tp_sync_free(dec);
        tp_sync_free(pf);
        tp_sync_free(pk);
        tp_sync_free(pf32);
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(g_dev[r]));
            CK(cudaStreamDestroy(s[r]));
        }
    }
};

struct Dev {
    float* in = nullptr;
    float* out = nullptr;
    uint16_t* out16 = nullptr;
    size_t cap = 0;
    void ensure(int r, size_t n) {
        if (n <= cap) return;
        CK(cudaSetDevice(g_dev[r]));
        if (in) CK(cudaFree(in));
        if (out) CK(cudaFree(out));
        if (out16) CK(cudaFree(out16));
        CK(cudaMalloc(&in, n * 4));
        CK(cudaMalloc(&out, n * 4));
        CK(cudaMalloc(&out16, n * 2));
        cap = n;
    }
    void release(int r) {
        CK(cudaSetDevice(g_dev[r]));
        if (in) CK(cudaFree(in));
        if (out) CK(cudaFree(out));
        if (out16) CK(cudaFree(out16));
        *this = Dev{};
    }
};

int fails = 0;

void fail(const char* what, const char* link, long long a, long long b) {
    if (++fails <= 20) std::printf("  FAIL %s (%s) %lld %lld\n", what, link, a, b);
}

// both ranks' threads run `body(r)`; the decode kernels spin on the other rank, the sliced calls rendezvous on the host
template <typename F>
void both(F&& body) {
    std::thread t1([&] { CK(cudaSetDevice(g_dev[1])); body(1); });
    CK(cudaSetDevice(g_dev[0]));
    body(0);
    t1.join();
}

void check_f32(Pair& p, Dev d[2], int rows, uint32_t seed, long long delay0 = 0, long long delay1 = 0,
               bool inplace = false, int extra = 0) {
    const size_t n = (size_t) rows * N + extra;
    std::vector<float> h[2] = {partial(n, seed), partial(n, seed + 1)};
    for (int r = 0; r < 2; ++r) {
        d[r].ensure(r, n);
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(d[r].in, h[r].data(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());   // a copy from pageable memory may return before it lands; the kernels run on
                                       // a non-blocking stream
    }
    both([&](int r) {
        const long long dl = r == 0 ? delay0 : delay1;
        if (dl > 0) spin_kernel<<<1, 1, 0, p.s[r]>>>(dl);
        tp_allreduce_f32(d[r].in, inplace ? d[r].in : d[r].out, (int) n, p.dec[r], p.s[r]);
        CK(cudaStreamSynchronize(p.s[r]));
    });
    std::vector<float> o[2] = {std::vector<float>(n), std::vector<float>(n)};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(o[r].data(), inplace ? d[r].in : d[r].out, n * 4, cudaMemcpyDeviceToHost));
    }
    size_t bad = 0, diff = 0;
    for (size_t i = 0; i < n; ++i) {
        const float want = h[0][i] + h[1][i];
        if (std::memcmp(&o[0][i], &want, 4) != 0) ++bad;
        if (std::memcmp(&o[0][i], &o[1][i], 4) != 0) ++diff;
    }
    if (bad) fail("f32 sum != p0 + p1", p.name, rows, (long long) bad);
    if (diff) fail("f32 rank 0 != rank 1", p.name, rows, (long long) diff);
}

// the prompt exchange on the packed prompt pair.  `late`: that rank's host pins and frees host memory and stays away
// longer than a kernel waits for its peer before it comes to the exchange; nothing may time out.
void check_met(Pair& p, Dev d[2], int n, uint32_t seed, int late = -1) {
    std::vector<float> h[2] = {partial((size_t) n, seed), partial((size_t) n, seed + 1)};
    for (int r = 0; r < 2; ++r) {
        d[r].ensure(r, (size_t) n);
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(d[r].in, h[r].data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
    }
    both([&](int r) {
        if (r == late) {
            void* pinned = nullptr;
            CK(cudaHostAlloc(&pinned, (size_t) 16 << 20, cudaHostAllocDefault));
            CK(cudaFreeHost(pinned));
            std::this_thread::sleep_for(std::chrono::nanoseconds(tp_detail::kTimeoutNs + tp_detail::kTimeoutNs / 5));
        }
        tp_allreduce_f32_met(d[r].in, d[r].out, n, p.pk[r], p.s[r]);
        CK(cudaStreamSynchronize(p.s[r]));
    });
    if (tp_sync_timed_out(p.pk[0])) {
        fail("prompt exchange timed out", p.name, n, late);
        std::string e;
        if (!tp_sync_recover(p.pk, 5000, e)) fail("recover after a prompt exchange", p.name, n, late);
        return;
    }
    std::vector<float> o[2] = {std::vector<float>((size_t) n), std::vector<float>((size_t) n)};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(o[r].data(), d[r].out, (size_t) n * 4, cudaMemcpyDeviceToHost));
    }
    size_t bad = 0, diff = 0;
    for (int i = 0; i < n; ++i) {
        const float want = h[0][i] + h[1][i];
        if (std::memcmp(&o[0][i], &want, 4) != 0) ++bad;
        if (std::memcmp(&o[0][i], &o[1][i], 4) != 0) ++diff;
    }
    if (bad) fail("prompt exchange sum != p0 + p1", p.name, n, (long long) bad);
    if (diff) fail("prompt exchange rank 0 != rank 1", p.name, n, (long long) diff);
}

void check_sliced(Pair& p, Dev d[2], int rows, bool produce, uint32_t seed, std::vector<uint16_t>* keep = nullptr,
                  long long delay0 = 0, long long delay1 = 0, TpSync* pair = nullptr) {
    TpSync* const ps = pair != nullptr ? pair : p.pf;
    const size_t n = (size_t) rows * N;
    std::vector<float> h[2] = {partial(n, seed), partial(n, seed + 1)};
    for (int r = 0; r < 2; ++r) {
        d[r].ensure(r, n);
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemset(d[r].out16, 0xff, n * 2));
        if (!produce) CK(cudaMemcpy(d[r].in, h[r].data(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
    }
    both([&](int r) {
        const long long dl = r == 0 ? delay0 : delay1;
        if (dl > 0) spin_kernel<<<1, 1, 0, p.s[r]>>>(dl);
        const auto prod = [&](int r0, int nr) {
            CK(cudaMemcpyAsync(d[r].in + (size_t) r0 * N, h[r].data() + (size_t) r0 * N, (size_t) nr * N * 4,
                               cudaMemcpyHostToDevice, p.s[r]));
        };
        const TpSliced t = produce ? tp_sliced_begin(d[r].in, d[r].out16, rows, N, ps[r], p.s[r], prod)
                                   : tp_sliced_begin(d[r].in, d[r].out16, rows, N, ps[r], p.s[r]);
        for (int sl = 0; sl < t.slices; ++sl) tp_sliced_slice(t, sl, ps[r], p.s[r]);
        tp_sliced_end(t, ps[r], p.s[r]);
        CK(cudaStreamSynchronize(p.s[r]));
    });
    std::vector<uint16_t> o[2] = {std::vector<uint16_t>(n), std::vector<uint16_t>(n)};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(o[r].data(), d[r].out16, n * 2, cudaMemcpyDeviceToHost));
    }
    size_t bad = 0, diff = 0, first = n;
    for (size_t i = 0; i < n; ++i) {
        if (o[0][i] != bf16_rn(h[0][i] + h[1][i])) {
            ++bad;
            if (first == n) first = i;
        }
        if (o[0][i] != o[1][i]) ++diff;
    }
    if (bad) fail(produce ? "sliced (producer) sum != bf16(p0 + p1)" : "sliced sum != bf16(p0 + p1)",
                  p.name, rows, (long long) first);
    if (diff) fail("sliced rank 0 != rank 1", p.name, rows, (long long) diff);
    if (keep) *keep = o[0];
}

#include "tp_allreduce_parity_lines.inc"
#include "tp_allreduce_parity_packed.inc"

#include "tp_allreduce_sliced_cases.inc"
// the distributed LM head over the decode pair: rank 1 pushes greedy keys (keep 1), per-slice top-k (keep 8) or its
// full logits (keep 0); rank 0 merges.  Contiguous halves (rank 1's ids from r0) or striped 128-row blocks.
void check_head(Pair& p, int T, int keep, bool striped, uint32_t seed, int winner = -1) {
    const int V = 8192, r0 = striped ? V / 2 : 4352, r1 = V - r0;
    const auto gid = [&](int rank, int c) { return striped ? (int) tp_head_stripe_id(rank, c) : rank * r0 + c; };
    std::vector<float> y0 = partial((size_t) T * r0, seed), y1 = partial((size_t) T * r1, seed + 1);
    if (winner >= 0) {
        const int sub = winner % TpSync::kHeadSub;
        if (winner < TpSync::kHeadSub) y0[sub * (r0 / TpSync::kHeadSub)] = 1.e6f;
        else y1[sub * (r1 / TpSync::kHeadSub)] = 1.e6f;
    }
    std::vector<float> want((size_t) T * V);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < r0; ++c) want[(size_t) t * V + gid(0, c)] = y0[(size_t) t * r0 + c];
        for (int c = 0; c < r1; ++c) want[(size_t) t * V + gid(1, c)] = y1[(size_t) t * r1 + c];
    }
    const bool host = p.link == TpLink::Host;
    float *logits = nullptr, *rows0 = nullptr, *y1d = nullptr, *stage = nullptr;
    int32_t *m_out = nullptr, *keep_d[2] = {nullptr, nullptr};
    CK(cudaSetDevice(g_dev[0]));
    CK(cudaMalloc(&logits, (size_t) T * V * 4));
    CK(cudaMemset(logits, 0xff, (size_t) T * V * 4));
    CK(cudaMalloc(&m_out, (size_t) T * 4));
    if (striped) {
        CK(cudaMalloc(&rows0, (size_t) T * r0 * 4));
        CK(cudaMemcpy(rows0, y0.data(), (size_t) T * r0 * 4, cudaMemcpyHostToDevice));
    } else {
        CK(cudaMemcpy2D(logits, (size_t) V * 4, y0.data(), (size_t) r0 * 4, (size_t) r0 * 4, (size_t) T,
                        cudaMemcpyHostToDevice));
    }
    if (host) CK(cudaHostAlloc(&stage, (size_t) T * r1 * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMalloc(&keep_d[r], 4));
        CK(cudaMemcpy(keep_d[r], &keep, 4, cudaMemcpyHostToDevice));
    }
    CK(cudaSetDevice(g_dev[1]));
    CK(cudaMalloc(&y1d, (size_t) T * r1 * 4));
    CK(cudaMemcpy(y1d, y1.data(), (size_t) T * r1 * 4, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    // On one card, keep=0 spins all kHeadSub * T blocks of tp_head_finish on the same SMs as tp_head_push; serialize
    // rank 1 before rank 0 for T > 1 on one card so SM saturation cannot stall the producer, while keeping concurrent
    // execution across two cards.
    if (p.dec[0].dev == p.dec[1].dev && T > 1) {
        CK(cudaSetDevice(g_dev[1]));
        tp_head_push(y1d, host ? stage : striped ? logits : logits + r0, keep_d[1], T, r0, r1, host ? r1 : V, p.dec[1],
                     p.s[1], striped);
        CK(cudaStreamSynchronize(p.s[1]));
        CK(cudaSetDevice(g_dev[0]));
        tp_head_finish(logits, m_out, host ? stage : nullptr, keep_d[0], T, r0, V, p.dec[0], p.s[0], striped, rows0);
        CK(cudaStreamSynchronize(p.s[0]));
    } else {
        both([&](int r) {
            if (r == 1)
                tp_head_push(y1d, host ? stage : striped ? logits : logits + r0, keep_d[1], T, r0, r1, host ? r1 : V,
                             p.dec[1], p.s[1], striped);
            else
                tp_head_finish(logits, m_out, host ? stage : nullptr, keep_d[0], T, r0, V, p.dec[0], p.s[0], striped,
                               rows0);
            CK(cudaStreamSynchronize(p.s[r]));
        });
    }
    std::vector<float> got((size_t) T * V);
    std::vector<int32_t> m((size_t) T);
    CK(cudaSetDevice(g_dev[0]));
    CK(cudaMemcpy(got.data(), logits, (size_t) T * V * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(m.data(), m_out, (size_t) T * 4, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (int t = 0; t < T; ++t) {
        const float* w = want.data() + (size_t) t * V;
        const float* g = got.data() + (size_t) t * V;
        int best = 0;
        for (int i = 1; i < V; ++i)
            if (w[i] > w[best]) best = i;
        if (keep <= 1 && m[(size_t) t] != best) ++bad;
        if (keep == 0 && std::memcmp(g, w, (size_t) V * 4) != 0) ++bad;
        if (keep > 1) {
            // rank 0's ids hold its logits; rank 1's hold -inf except each of its 8 slices' top `keep`
            std::vector<float> e(w, w + V);
            const int r1v = r1 / 4;
            for (int sub = 0; sub < TpSync::kHeadSub; ++sub) {
                const int c_lo = 4 * (int) (((int64_t) sub * r1v) / TpSync::kHeadSub);
                const int c_hi = 4 * (int) (((int64_t) (sub + 1) * r1v) / TpSync::kHeadSub);
                std::vector<int> ids;
                for (int c = c_lo; c < c_hi; ++c) ids.push_back(gid(1, c));
                std::partial_sort(ids.begin(), ids.begin() + keep, ids.end(), [&](int x, int y) {
                    return w[x] > w[y] || (w[x] == w[y] && x < y);
                });
                for (size_t j = (size_t) keep; j < ids.size(); ++j) e[(size_t) ids[j]] = -INFINITY;
            }
            if (std::memcmp(g, e.data(), (size_t) V * 4) != 0) ++bad;
        }
    }
    CK(cudaFree(logits));
    CK(cudaFree(m_out));
    if (rows0) CK(cudaFree(rows0));
    if (stage) CK(cudaFreeHost(stage));
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaFree(keep_d[r]));
    }
    CK(cudaSetDevice(g_dev[1]));
    CK(cudaFree(y1d));
    if (bad) fail(striped ? "striped head != reference" : "head != reference", p.name, T * 100 + keep, (long long) bad);
}

// the shared primitives on one pair; the packed and sequence-parallel paths need P2P.  The sliced variants interleave
// on one pair, so each sees the host rendezvous counters the others left.
void run_shared(Pair& p, Dev d[2]) {
    const int f0 = fails;
    for (int n : {1, 17, 64}) check_allmax(p, n, 40u + (uint32_t) n);
    for (int T : {1, 5, 16, 17, TpSync::kHeadMaxT})
        for (int keep : {1, 8, 0})
            for (bool striped : {false, true}) check_head(p, T, keep, striped, 60u + (uint32_t) (T * 8 + keep));
    const bool p2p = p.link == TpLink::P2P;
    for (int rows : {300, 3800, 4097, 9000}) {
        check_sliced_f32(p, d, rows, 8000u + (uint32_t) rows);
        if (p2p)
            for (bool two : {false, true}) {
                check_sliced_packed(p, d, rows, false, two, 8100u + (uint32_t) rows);
                check_sliced_packed(p, d, rows, true, two, 8200u + (uint32_t) rows);
            }
        if (p2p)
            for (bool reduce : {true, false}) check_sp(p, d, rows, reduce, 8300u + (uint32_t) rows);
        // the BF16-output all-reduce on the same pair, after the others moved its counters
        check_sliced(p, d, rows, false, 8400u + (uint32_t) rows, nullptr, 0, 0, p.pf32);
    }
    if (p2p) check_sp(p, d, 2, true, 8500u);
    std::printf("%s: shared primitives %s\n", p.name, fails == f0 ? "ok" : "FAILED");
}

// plain copies of `bytes` from and to each rank's VRAM, both ways at once, as the sliced all-reduce moves them: over
// P2P each rank copies into the peer's VRAM; over host memory each rank copies out to pinned host memory and in from
// it at the same time.  Best of five of the slower rank's µs
double plain_copy_us(const Pair& p, size_t bytes) {
    const bool host = p.link == TpLink::Host;
    void* src[2] = {nullptr, nullptr};
    void* dst[2] = {nullptr, nullptr};
    void* hin[2] = {nullptr, nullptr};
    void* din[2] = {nullptr, nullptr};
    cudaStream_t in_s[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMalloc(&src[r], bytes));
        if (host) {
            CK(cudaHostAlloc(&dst[r], bytes, cudaHostAllocPortable));
            CK(cudaHostAlloc(&hin[r], bytes, cudaHostAllocPortable));
            CK(cudaMalloc(&din[r], bytes));
            CK(cudaStreamCreateWithFlags(&in_s[r], cudaStreamNonBlocking));
        } else {
            CK(cudaSetDevice(g_dev[1 - r]));
            CK(cudaMalloc(&dst[r], bytes));
        }
    }
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        double us[2] = {0, 0};
        both([&](int r) {
            CK(cudaStreamSynchronize(p.s[r]));
            const auto a = std::chrono::steady_clock::now();
            CK(cudaMemcpyAsync(dst[r], src[r], bytes, cudaMemcpyDefault, p.s[r]));
            if (host) CK(cudaMemcpyAsync(din[r], hin[r], bytes, cudaMemcpyDefault, in_s[r]));
            CK(cudaStreamSynchronize(p.s[r]));
            if (host) CK(cudaStreamSynchronize(in_s[r]));
            us[r] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
        });
        best = std::min(best, std::max(us[0], us[1]));
    }
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaFree(src[r]));
        if (host) {
            CK(cudaFreeHost(dst[r]));
            CK(cudaFreeHost(hin[r]));
            CK(cudaFree(din[r]));
            CK(cudaStreamDestroy(in_s[r]));
        } else {
            CK(cudaFree(dst[r]));
        }
    }
    return best;
}

void bench_decode(Pair& p, Dev d[2]) {
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 64}) {
        const int n = rows * N;
        for (int r = 0; r < 2; ++r) d[r].ensure(r, (size_t) n);
        cudaGraphExec_t ge[2] = {nullptr, nullptr};
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(g_dev[r]));
            std::vector<float> start(n, r ? -1.f : 1.f);
            CK(cudaMemcpyAsync(d[r].in, start.data(), n * sizeof(float), cudaMemcpyHostToDevice, p.s[r]));
            CK(cudaStreamSynchronize(p.s[r]));
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(p.s[r], cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < 100; ++k) tp_allreduce_f32(d[r].in, d[r].in, n, p.dec[r], p.s[r]);
            CK(cudaStreamEndCapture(p.s[r], &g));
            CK(cudaGraphInstantiate(&ge[r], g, 0));
            CK(cudaGraphDestroy(g));
        }
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(g_dev[r]));
                CK(cudaGraphLaunch(ge[r], p.s[r]));
            }
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(g_dev[r]));
                CK(cudaStreamSynchronize(p.s[r]));
            }
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100);
        }
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(g_dev[r]));
            CK(cudaGraphExecDestroy(ge[r]));
            std::vector<float> sum(n);
            CK(cudaMemcpy(sum.data(), d[r].in, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (!std::all_of(sum.begin(), sum.end(), [](float v) { return v == 0.f; }))
                fail("in-place graph sum", p.name, rows, r);
        }
        if (tp_sync_timed_out(p.dec[0])) fail("decode benchmark timeout", p.name, rows, 0);
        std::printf("%s: bench decode all-reduce T=%d: %.2f us\n", p.name, rows, best);
    }
}

void check_decode(Pair& p, Dev d[2]) {
    const int before = fails;
    for (int cap : {-4, 1, 2, 3, 5}) {
        TpSync bad[2];
        std::string err;
        if (tp_sync_alloc(bad, g_dev[0], g_dev[1], cap, 0, p.link, err)) {
            tp_sync_free(bad);
            fail("accepted invalid capacity", p.name, cap, 0);
        }
    }
    for (int r = 0; r < 2; ++r) {
        if (p.pf[r].my_lines != nullptr) fail("rings of tagged words without `lines`", p.name, r, 0);
        if ((p.dec[r].my_lines != nullptr) != (p.link == TpLink::Host))
            fail("rings of tagged words: for host memory, and only there", p.name, r, 0);
    }
    // Lazy loading a delay kernel while its peer spins can synchronize the
    // entire context. Load it first, then prime both head kernels in order.
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        cudaFuncAttributes attr;
        CK(cudaFuncGetAttributes(&attr, spin_kernel));
    }
    check_head(p, 5, 1, false, 101);
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 64, 65}) check_f32(p, d, rows, 101 + rows, 0, 20000, true);
    check_f32(p, d, 8, 181, 20000, 0, true, 4);
    if (p.link == TpLink::Host) {
        check_lines_mixed(p, d, 300);
        // a rank so late that the other looks at the abort word and the clock many times
        check_f32(p, d, TpSync::kLineRows, 61, 200000000, 0);
        check_f32(p, d, TpSync::kLineRows, 63, 0, 200000000);
        check_lines_special(p, d);
        check_lines_queued(p, d, 200);
    }
    if (tp_sync_timed_out(p.dec[0])) fail("unexpected timeout before head", p.name, 0, 0);
    // Force the greedy winner into each rank and slice in the concurrent T=1 case.
    for (int j = 0; j < 2 * TpSync::kHeadSub; ++j) check_head(p, 1, 1, false, 69, j);
    for (bool striped : {false, true})
        for (int keep : {0, 1, 8, 64}) check_head(p, 5, keep, striped, 100 + keep);
    if (p.link == TpLink::Host) {
        constexpr int width = 512, rows = 3;
        float* stage = nullptr;
        CK(cudaHostAlloc(&stage, rows * width * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable));
        const auto values = partial(rows * width, 37);
        CK(cudaSetDevice(g_dev[1]));
        CK(cudaMemcpy(d[1].in, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        for (bool striped : {false, true}) {
            both([&](int r) {
                if (r) tp_push_logits_f32(d[r].in, stage, rows, width, width, p.dec[r], p.s[r]);
                else tp_wait_logits(p.dec[r], p.s[r], stage, d[r].out, rows, width, width, striped);
                CK(cudaStreamSynchronize(p.s[r]));
            });
            CK(cudaSetDevice(g_dev[0]));
            std::vector<float> got(2 * rows * width);
            CK(cudaMemcpy(got.data(), d[0].out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < rows * width; ++i) {
                const int col = i % width;
                const int id = striped ? tp_head_stripe_id(1, col) : width + col;
                if (got[2 * width * (i / width) + id] != values[i]) { fail("staged logits", p.name, striped, i); break; }
            }
        }
        CK(cudaFreeHost(stage));
    }
    for (int rows : {1, 4, 8, 9}) {
        CK(cudaSetDevice(g_dev[0]));
        const int n = rows * N;
        CK(cudaMemsetAsync(d[0].out, 0xa5, n * sizeof(float), p.s[0]));
        tp_sync_abort(p.dec[0]);
        tp_allreduce_f32(d[0].in, d[0].out, n, p.dec[0], p.s[0]);
        tp_wait_logits(p.dec[0], p.s[0], d[0].in, d[0].out, rows, N / 2, N / 2);
        CK(cudaStreamSynchronize(p.s[0]));
        std::vector<unsigned> out(n);
        CK(cudaMemcpy(out.data(), d[0].out, n * sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::all_of(out.begin(), out.end(), [](unsigned v) { return v == 0xa5a5a5a5u; }))
            fail("aborted rank consumed inbox", p.name, rows, 0);
        std::string err;
        if (!tp_sync_recover(p.dec, 5000, err)) { fail("decode recovery", p.name, rows, 0); return; }
        check_f32(p, d, rows, 200 + rows, 0, 0, true);
    }
    if (p.link == TpLink::Host) {
        check_lines_partial(p, d);
        check_lines_absent(p, d);
    }
    std::printf("%s: in-place, distributed head, abort and reuse %s\n", p.name, before == fails ? "ok" : "FAILED");
}

void run_link(TpLink link, const char* name, bool bench, bool decode_only = false, bool quick = false) {
    Pair p;
    p.name = name;
    std::string err;
    if (!p.open(link, err)) {
        std::printf("FAIL open %s: %s\n", p.name, err.c_str());
        ++fails;
        return;
    }
    Dev d[2];
    if (!decode_only) check_decode(p, d);
    if (decode_only || quick) {
        if (decode_only) bench_decode(p, d);
        for (int r = 0; r < 2; ++r) d[r].release(r);
        p.close();
        return;
    }
    const int f0 = fails;
    for (int rows : {1, 2, 3, 9, 16, 17, 64, 65, 200})   // 65 and 200 rows: past the 64-row inbox, in pieces
        check_f32(p, d, rows, 100u + (uint32_t) rows);
    for (int rows : {300, 3800, 4096, 4097, 5000, 8192, 9000})
        for (bool prod : {false, true}) {
            check_sliced(p, d, rows, prod, 7000u + (uint32_t) rows);
            check_packed(p, d, rows, prod, 7500u + (uint32_t) rows, true);
        }
    for (int n : {4, 184, 4096, 3 * 4096 + 8})   // the last one past the pair's inbox, in pieces
        check_met(p, d, n, 300u + (uint32_t) n);
    std::printf("%s: parity %s\n", p.name, fails == f0 ? "ok" : "FAILED");
    const int fl = fails;
    for (int late : {0, 1}) check_met(p, d, 184, 400u + (uint32_t) late, late);
    std::printf("%s: prompt exchange with a late host %s\n", p.name, fails == fl ? "ok" : "FAILED");
    run_shared(p, d);
    // stress: mixed sizes, random delays on either rank, decode and prompt calls interleaved
    const int f1 = fails;
    std::mt19937 rng(9);
    const bool one_card = p.dec[0].dev == p.dec[1].dev;
    for (int i = 0; i < (one_card ? 250 : 2000) && fails - f1 < 5; ++i) {
        const long long dl = (long long) (rng() % 4) * 20000;
        const bool on0 = rng() & 1;
        if (rng() % 8 == 0 || one_card) {
            const int rows = 257 + (int) (rng() % 8000);
            const bool prod = rng() & 1;
            if (rng() & 1) check_sliced(p, d, rows, prod, (uint32_t) i, nullptr, on0 ? dl : 0, on0 ? 0 : dl);
            else check_packed(p, d, rows, prod, (uint32_t) i, false, on0 ? dl : 0, on0 ? 0 : dl);
            check_met(p, d, 4 + 4 * (i * 37 % 1024), (uint32_t) i);
        } else {
            const int rows = 1 + (int) (rng() % 128);
            check_f32(p, d, rows, (uint32_t) i, on0 ? dl : 0, on0 ? 0 : dl);
        }
    }
    std::printf("%s: stress %s\n", p.name, fails == f1 ? "ok" : "FAILED");
    const int f2 = fails;
    // 0: host abort (decode), 1: (sliced), 2: decode timeout, 3: host abort (packed), 4: (before a prompt exchange); the
    // decode ones also with 8 rows, which cross host memory as tagged words
    const struct { int mode, rows; const char* name; } cases[] = {
        {0, 9, "host abort (decode, 9 rows)"}, {0, 8, "host abort (decode, 8 rows)"}, {1, 300, "host abort (sliced)"},
        {2, 9, "lone decode all-reduce of 9 rows"}, {2, 8, "lone decode all-reduce of 8 rows"},
        {3, 300, "host abort (packed)"}, {4, 0, "host abort (prompt exchange)"}};
    for (const auto& [mode, rows, name] : cases) {
        d[0].ensure(0, (size_t) 64 * N);
        CK(cudaSetDevice(g_dev[0]));
        const auto t0 = std::chrono::steady_clock::now();
        std::thread raiser;
        if (mode != 2) raiser = std::thread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            tp_sync_abort(p.dec[0]);
            tp_sync_abort(p.pf[0]);
            tp_sync_abort(p.pk[0]);
        });
        if (mode == 1) {
            const TpSliced t = tp_sliced_begin(d[0].in, d[0].out16, rows, N, p.pf[0], p.s[0]);
            if (t.live) fail("sliced begin alone did not see the abort", p.name, 0, 0);
        } else if (mode == 3) {
            const TpSliced t = tp_packed_begin(d[0].in, d[0].out16, rows, N, p.pk[0], p.s[0]);
            if (t.live) fail("packed begin alone did not see the abort", p.name, 0, 0);
        } else if (mode == 4) {
            tp_allreduce_f32_met(d[0].in, d[0].out, 184, p.pk[0], p.s[0]);
        } else {
            tp_allreduce_f32(d[0].in, d[0].out, rows * N, p.dec[0], p.s[0]);
        }
        CK(cudaStreamSynchronize(p.s[0]));
        if (raiser.joinable()) raiser.join();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        TpSync* pair = mode == 1 ? p.pf : mode >= 3 ? p.pk : p.dec;
        if (!tp_sync_timed_out(pair[0]) || !tp_sync_timed_out(pair[1])) fail("the failure is not reported", p.name, mode, 0);
        std::string e;
        if (!tp_sync_recover(p.dec, 5000, e) || !tp_sync_recover(p.pf, 5000, e) || !tp_sync_recover(p.pk, 5000, e)) {
            fail("recover", p.name, mode, 0);
            std::printf("    %s\n", e.c_str());
        }
        if (tp_sync_timed_out(pair[0])) fail("still failed after recover", p.name, mode, 0);
        std::printf("%s: %s ended after %.0f ms, reset\n", p.name, name, ms);
        for (int i = 0; i < 100; ++i) {
            if (i % 20 == 0) check_sliced(p, d, 257 + i * 80, i & 1, 900u + (uint32_t) i);
            else if (i % 20 == 10) check_packed(p, d, 257 + i * 80, i & 1, 900u + (uint32_t) i);
            else if (i % 20 == 5) check_met(p, d, 184, 950u + (uint32_t) i);
            else check_f32(p, d, 1 + i % 64, 500u + (uint32_t) i);
        }
    }
    std::printf("%s: abort and reset %s\n", p.name, fails == f2 ? "ok" : "FAILED");
    if (bench) {
        bench_decode(p, d);
        for (bool met : {false, true}) {   // back-to-back exchanges of a layer's scales on the prompt pair
            const int n = 184, calls = 2000;
            double best = 1e30;
            for (int rep = 0; rep < 5; ++rep) {
                std::atomic<double> us{0};
                both([&](int r) {
                    CK(cudaStreamSynchronize(p.s[r]));
                    const auto a = std::chrono::steady_clock::now();
                    for (int i = 0; i < calls; ++i) {
                        if (met) tp_allreduce_f32_met(d[r].in, d[r].out, n, p.pk[r], p.s[r]);
                        else tp_allreduce_f32(d[r].in, d[r].out, n, p.pk[r], p.s[r]);
                    }
                    CK(cudaStreamSynchronize(p.s[r]));
                    if (r == 0) us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
                });
                best = std::min(best, us.load());
            }
            if (tp_sync_timed_out(p.pk[0])) fail("prompt exchange benchmark timeout", p.name, n, met);
            std::printf("%s: bench prompt exchange of %d floats%s: %.2f us\n", p.name, n, met ? ", hosts met" : "", best / calls);
        }
        const int rows = 8192;
        for (bool packed : {false, true}) {
            double best = 1e30;
            for (int rep = 0; rep < 5; ++rep) {
                for (int r = 0; r < 2; ++r) d[r].ensure(r, (size_t) rows * N);
                std::atomic<double> us{0};
                both([&](int r) {
                    TpSync& ps = packed ? p.pk[r] : p.pf[r];
                    CK(cudaStreamSynchronize(p.s[r]));
                    const auto a = std::chrono::steady_clock::now();
                    const TpSliced t = packed ? tp_packed_begin(d[r].in, d[r].out16, rows, N, ps, p.s[r])
                                              : tp_sliced_begin(d[r].in, d[r].out16, rows, N, ps, p.s[r]);
                    for (int sl = 0; sl < t.slices; ++sl)
                        packed ? tp_packed_slice(t, sl, ps, p.s[r]) : tp_sliced_slice(t, sl, ps, p.s[r]);
                    if (packed) tp_packed_end(t, ps, p.s[r]);
                    else tp_sliced_end(t, ps, p.s[r]);
                    CK(cudaStreamSynchronize(p.s[r]));
                    if (r == 0) us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
                });
                best = std::min(best, us.load());
            }
            // each rank: its packed partial out, or half the FP32 partial and half the BF16 sums
            const double bytes = packed ? (double) rows * (double) basalt::kernels::tp_row_bytes(N) : (double) rows * N * 3.0;
            const double plain = plain_copy_us(p, (size_t) bytes);
            std::printf("%s: bench plain copy %.0f MB: %.0f us, %.1f GB/s each way\n", p.name, bytes / 1e6, plain, bytes / plain / 1e3);
            std::printf("%s: bench %s all-reduce %d rows: %.0f us, %.1f GB/s each way (%.0f%% of the plain copy)\n", p.name,
                        packed ? "packed" : "sliced", rows, best, bytes / best / 1e3, 100.0 * plain / best);
        }
    }
    for (int r = 0; r < 2; ++r) d[r].release(r);
    p.close();
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("tp_allreduce_parity: needs a CUDA device; skipped\n");
        return 77;
    }
    const bool decode_only = argc > 1 && std::strcmp(argv[1], "--bench-decode") == 0;
    const bool quick = argc > 1 && std::strcmp(argv[1], "--decode") == 0;
    if (decode_only && count < 2) return 77;
    g_dev[0] = g_dev[1] = 0;
    if (!decode_only) run_link(TpLink::P2P, "VRAM mailboxes, one card", false, false, quick);
    if (count < 2) {
        std::printf("tp_allreduce_parity: one CUDA device, the pair's links not run\n");
    } else {
        g_dev[1] = 1;
        std::string err;
        TpLink l;
        run_link(TpLink::Host, tp_link_name(TpLink::Host), bench, decode_only, quick);
        if (tp_link_choose(0, 1, "p2p", l, err)) run_link(TpLink::P2P, tp_link_name(TpLink::P2P), bench, decode_only, quick);
        else std::printf("p2p: not available (%s)\n", err.c_str());
        if (!decode_only && !quick) {   // the tagged words and the late host again with the ranks on the other cards
            g_dev[0] = 1;
            g_dev[1] = 0;
            Pair p;
            p.name = "host memory, ranks swapped";
            Dev d[2];
            const int fl = fails;
            if (!p.open(TpLink::Host, err)) {
                std::printf("FAIL open %s: %s\n", p.name, err.c_str());
                ++fails;
            } else {
                check_lines_mixed(p, d, 300);
                check_lines_special(p, d);
                check_met(p, d, 184, 420u);
                for (int late : {0, 1}) check_met(p, d, 184, 430u + (uint32_t) late, late);
                for (int r = 0; r < 2; ++r) d[r].release(r);
                p.close();
            }
            std::printf("%s: tagged words, prompt exchange with a late host %s\n", p.name, fails == fl ? "ok" : "FAILED");
        }
    }
    std::printf("packed sums against the exact sums: max abs %.3e, rms relative %.3e\n", g_coded.most, std::sqrt(g_coded.err / g_coded.all));
    std::printf("tp_allreduce_parity: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
