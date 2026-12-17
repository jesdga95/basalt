// src/models/deepseek41/ops_parity.cpp - the layer loop's copy kernels across the bus: copy_rows (the routed experts'
// rows to mapped host memory and back) and copy_words (their ids), against the source bytes, with nothing written past
// the end, at the decode geometry (5120-wide rows, windows of 1 to 8 rows, 6 ids per row) and short counts. Prints
// microbench lines.
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

constexpr int kN = 5120, kMaxT = 8, kMaxWords = 64;

template <class T>
T* mapped(size_t n, T** dev) {
    T* h = nullptr;
    check(cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped), "cudaHostAlloc");
    check(cudaHostGetDevicePointer((void**) dev, h, 0), "cudaHostGetDevicePointer");
    return h;
}

// Compare all live plan fields with a scalar regrouping. The pointer values are opaque
// labels here. No expert arithmetic is involved. Include empty shares and repeated experts.
void check_routes(dstest::Verdict& v, cudaStream_t st) {
    std::mt19937 rng(41);
    for (int mode = 0; mode < 4; ++mode) {
        std::vector<RouteHome> homes(384);
        for (size_t e = 0; e < homes.size(); ++e) {
            const bool remote = mode == 2 || (mode == 3 && (rng() & 1));
            const auto ptr = 0x123456780000ull + e * 256;
            homes[e] = remote ? RouteHome{0, ptr} : RouteHome{ptr, 0};
        }
        Dev<RouteHome> table(homes);
        Dev<DeviceRoutePlan> local(1), peer(1);
        for (int T = 1; T <= kMaxT; ++T) {
            const int k = 6, n = T * k;
            std::vector<int32_t> ids(n);
            for (int j = 0; j < n; ++j) ids[j] = j % k == 0 ? 383 : (int) (rng() % 383);
            Dev<int32_t> dids(ids);
            auto run = [&](void* s) { plan_routes(dids.p, table.p, n, k, local.p, mode ? peer.p : nullptr, s); };
            run(st);
            check(cudaStreamSynchronize(st), "route plan");
            size_t written = 0;
            for (int remote = 0; remote <= (mode != 0); ++remote) {
                const DeviceRoutePlan plan = (remote ? peer : local).down()[0];
                int g = 0, at = 0;
                for (int e = 0; e < (int) homes.size(); ++e) {
                    const auto p = remote ? homes[e].peer : homes[e].local;
                    if (!p) continue;
                    const int start = at;
                    for (int j = 0; j < n; ++j) {
                        if (ids[j] != e) continue;
                        v.expect(plan.dst[at] == (remote ? at : j) && plan.tok[at] == j / k &&
                                 (!remote || plan.row[at] == j), "route destination and token");
                        ++at;
                    }
                    if (at == start) continue;
                    v.expect(plan.ptr[g] == p && plan.start[g] == start, "route group");
                    ++g;
                }
                v.expect(plan.start[g] == at && plan.counts[0] == g && plan.counts[1] == at, "route counts");
                written += g * 12 + at * (remote ? 12 : 8) + 12;
            }
            if (T == 6 && (mode == 0 || mode == 3)) {
                // Logical bytes requested per share, both destinations on the same test GPU.
                dstest::bench_line(mode ? "plan_routes T=6 two shares" : "plan_routes T=6 one share",
                                   dstest::bench_stream_us(run), written + (mode ? 2 : 1) * n * 12);
            }
        }
    }
}

}  // namespace

int main() {
    dstest::Verdict v;
    cudaStream_t st;
    check(cudaStreamCreate(&st), "stream");
    check_routes(v, st);
    float* dxh = nullptr;
    float* xh = mapped<float>((size_t) kMaxT * kN, &dxh);
    int32_t* dwh = nullptr;
    int32_t* wh = mapped<int32_t>(kMaxWords, &dwh);

    for (int T : {1, 2, 3, 5, 8}) {
        const std::vector<float> x = dstest::randn((size_t) T * kN, 7 + T);
        Dev<float> dx(x), back((size_t) kMaxT * kN);
        std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
        copy_rows(dx.p, dxh, T * kN, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(xh, x.data(), x.size() * sizeof(float)) == 0;
        const bool tail = std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -1.f; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(float), st), "memset");
        copy_rows(dxh, back.p, T * kN, st);
        const std::vector<float> b = back.down();
        const bool same_back = std::memcmp(b.data(), x.data(), x.size() * sizeof(float)) == 0;
        std::printf("copy_rows T=%d: to host %s, past the end %s, back %s\n", T, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_rows moves the rows' bytes and nothing else");
    }

    std::mt19937 g(11);
    for (int n : {1, 3, 5, 6, 18, 30, 48}) {
        std::vector<int32_t> w((size_t) n);
        for (int32_t& e : w) e = (int32_t) (g() & 0x7fffffff);
        Dev<int32_t> dw(w), back(kMaxWords);
        std::fill(wh, wh + kMaxWords, -1);
        copy_words(dw.p, dwh, n, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(wh, w.data(), w.size() * sizeof(int32_t)) == 0;
        const bool tail = std::all_of(wh + n, wh + kMaxWords, [](int32_t e) { return e == -1; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(int32_t), st), "memset");
        copy_words(dwh, back.p, n, st);
        const std::vector<int32_t> b = back.down();
        const bool same_back = std::memcmp(b.data(), w.data(), w.size() * sizeof(int32_t)) == 0 &&
                               std::all_of(b.begin() + n, b.end(), [](int32_t e) { return e == 0; });
        std::printf("copy_words %3d: to host %s, past the end %s, back %s\n", n, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_words moves the words and nothing else");
    }

    Dev<float> dx((size_t) kMaxT * kN);
    for (int T : {1, 3}) {
        char name[64];
        std::snprintf(name, sizeof name, "copy_rows T=%d to host", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) { copy_rows(dx.p, dxh, T * kN, s); }),
                           (double) T * kN * 4);
    }
    Dev<int32_t> dw(kMaxWords);
    dstest::bench_line("copy_words 18 to host", dstest::bench_stream_us([&](void* s) { copy_words(dw.p, dwh, 18, s); }),
                       18.0 * 4);
    cudaFreeHost(xh);
    cudaFreeHost(wh);
    cudaStreamDestroy(st);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
