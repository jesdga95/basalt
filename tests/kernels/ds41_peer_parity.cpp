// tests/kernels/ds41_peer_parity.cpp - a second card's share of a layer's experts against the main card's grouped kernels,
// bit for bit on the real geometry, whatever the share's size and the rows it lands in, and with experts the card fetched
// into its scratch slots for the share.
//
//     build/ds41_peer_parity            the checks (passes with a note on one card)
//     build/ds41_peer_parity --bench    the checks, then a microbench line per format and share size, from the plan's
//                                       word to the rows, alone and with a slot's copy in and out queued on the card
//                                       just before it, and for experts fetched over the card's link, from the fetch
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace basalt::core::detail {
void reject_peer_pair_for_test(int a, int b);
}  // namespace basalt::core::detail

namespace kg = basalt::kernels;

namespace {

constexpr int H = 5120, FF = 2304, NB = 8, max_rows = 3 * 16;
constexpr float kLimit = 10.0f;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        ++g_fail;
    }
}

uint16_t f16_bits(float scale, std::mt19937& rng) {
    std::uniform_int_distribution<int> man(0, 1023);
    const int e = 15 + (int) std::floor(std::log2(scale));
    return (uint16_t) ((e << 10) | man(rng));
}

// rows of n values: random bytes with a finite fp16 scale in each block
std::vector<uint8_t> random_rows(int type, int64_t rows, int64_t n, float scale, std::mt19937& rng) {
    const size_t rb = ggml_row_size((ggml_type) type, n), bs = ggml_type_size((ggml_type) type);
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = f16_bits(scale, rng);
        if (type == GGML_TYPE_IQ1_M) {   // the fp16 scale sits in the top nibbles of the block's last four int16
            for (int i = 0; i < 4; ++i) {
                uint16_t sc;
                std::memcpy(&sc, &w[o + bs - 8 + 2 * (size_t) i], 2);
                sc = (uint16_t) ((sc & 0x0FFF) | (((h >> (4 * i)) & 0xF) << 12));
                std::memcpy(&w[o + bs - 8 + 2 * (size_t) i], &sc, 2);
            }
            continue;
        }
        std::memcpy(&w[o], &h, 2);
    }
    return w;
}

// NVFP4 rows: ggml's rounding of N(0, sd) values
std::vector<uint8_t> nvfp4_rows(int64_t rows, int64_t n, float sd, std::mt19937& rng) {
    const size_t rb = ggml_row_size(GGML_TYPE_NVFP4, n);
    std::vector<uint8_t> w((size_t) rows * rb);
    std::vector<float> x((size_t) n);
    std::normal_distribution<float> nd(0.f, sd);
    for (int64_t r = 0; r < rows; ++r) {
        for (auto& v : x) v = nd(rng);
        ggml_get_type_traits(GGML_TYPE_NVFP4)->from_float_ref(x.data(), w.data() + (size_t) r * rb, n);
    }
    return w;
}

template <class T>
T* dalloc(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}

const char* nm(int t) {
    return t == GGML_TYPE_IQ2_XXS ? "IQ2_XXS" : t == GGML_TYPE_IQ2_XS ? "IQ2_XS" : t == GGML_TYPE_IQ1_M ? "IQ1_M"
         : t == GGML_TYPE_NVFP4 ? "NVFP4" : "?";
}

void one_pair(int gu, int d, bool bench, const float* h_x, float* h_rows, cudaStream_t s) {
    std::mt19937 rng(700 + gu * 7 + d);
    const kg::NativeExpertLayout L = kg::native_expert_layout(gu, d, H, FF);
    std::vector<std::vector<uint8_t>> blob;
    for (int b = 0; b < NB; ++b) {
        const bool fp4 = gu == GGML_TYPE_NVFP4;   // NVFP4: ggml-rounded rows and the scale tail {s_gate, s_up, s_down, 0}
        auto g = fp4 ? nvfp4_rows(FF, H, 0.1f, rng) : random_rows(gu, FF, H, 0.002f, rng);
        auto u = fp4 ? nvfp4_rows(FF, H, 0.1f, rng) : random_rows(gu, FF, H, 0.002f, rng);
        auto dn = fp4 ? nvfp4_rows(H, FF, 0.1f, rng) : random_rows(d, H, FF, 0.0005f, rng);
        g.insert(g.end(), u.begin(), u.end());
        g.insert(g.end(), dn.begin(), dn.end());
        if (fp4) {
            const float t4[4] = {1.3f, 1.1f, 0.02f, 0.f};
            g.insert(g.end(), (const uint8_t*) t4, (const uint8_t*) t4 + 16);
        }
        check(g.size() == L.bytes, "layout bytes");
        blob.push_back(std::move(g));
    }

    // the main card: every expert over the activation in h_x
    const size_t slot = (L.bytes + 255) & ~(size_t) 255;
    auto* blobs = dalloc<uint8_t>(slot * NB);
    for (int b = 0; b < NB; ++b) ck(cudaMemcpy(blobs + slot * b, blob[(size_t) b].data(), L.bytes, cudaMemcpyHostToDevice), "blob");
    auto* dx = dalloc<float>(H);
    ck(cudaMemcpy(dx, h_x, H * sizeof(float), cudaMemcpyHostToDevice), "x");
    auto* xq = dalloc<uint8_t>(kg::native_q8_1_bytes(H, 1));
    kg::quantize_q8_1_rows(dx, 1, H, xq, s);
    std::vector<unsigned long long> gptr;
    std::vector<int32_t> start, dst, tk;
    for (int b = 0; b < NB; ++b) {
        gptr.push_back((unsigned long long) (blobs + slot * b));
        start.push_back(b);
        dst.push_back(b);
        tk.push_back(0);
    }
    start.push_back(NB);
    auto* dptr = dalloc<unsigned long long>(NB);
    auto* dstart = dalloc<int32_t>(NB + 1);
    auto* dng = dalloc<int32_t>(1);
    auto* ddst = dalloc<int32_t>(NB);
    auto* dtok = dalloc<int32_t>(NB);
    const int32_t ng = NB;
    ck(cudaMemcpy(dptr, gptr.data(), NB * 8, cudaMemcpyHostToDevice), "ptr");
    ck(cudaMemcpy(dstart, start.data(), (NB + 1) * 4, cudaMemcpyHostToDevice), "start");
    ck(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice), "ng");
    ck(cudaMemcpy(ddst, dst.data(), NB * 4, cudaMemcpyHostToDevice), "dst");
    ck(cudaMemcpy(dtok, tk.data(), NB * 4, cudaMemcpyHostToDevice), "tok");
    auto* scr = dalloc<uint8_t>(kg::native_expert_scratch_bytes(NB, FF));
    auto* dout = dalloc<float>((size_t) NB * H);
    kg::native_expert_grouped_clamped(L, kLimit, dptr, dstart, dng, ddst, dtok, NB, NB, xq, scr, dout, s);
    ck(cudaStreamSynchronize(s), "main");
    std::vector<float> main_rows((size_t) NB * H);
    ck(cudaMemcpy(main_rows.data(), dout, main_rows.size() * sizeof(float), cudaMemcpyDeviceToHost), "rows");

    // the second card: shares of every size, landing in rows other than their order
    basalt::core::PeerExperts peer;
    std::string err;
    if (!peer.open_plain(1, 1, NB, H, FF, h_rows, err)) {
        std::printf("FAIL: open: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    if (!peer.open_slots(std::vector<int64_t>(NB, (int64_t) L.bytes), err) || !peer.open_scratch(4, L.bytes, err)) {
        std::printf("FAIL: slots: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    uint8_t* stage = nullptr;
    ck(cudaHostAlloc((void**) &stage, L.bytes, cudaHostAllocPortable), "stage");
    uint8_t* pinned = nullptr;   // every blob in pinned memory, as the RAM tier holds them: the fetches' sources
    ck(cudaHostAlloc((void**) &pinned, slot * NB, cudaHostAllocPortable), "pinned blobs");
    for (int b = 0; b < NB; ++b) std::memcpy(pinned + slot * b, blob[(size_t) b].data(), L.bytes);
    for (int b = 0; b < NB; ++b) {
        peer.admit(0, b, b);
        std::memcpy(stage, blob[(size_t) b].data(), L.bytes);
        check(cudaMemcpy(peer.slot_ptr(b), stage, L.bytes, cudaMemcpyHostToDevice) == cudaSuccess, "fill");
    }
    kg::NativeExpertLayout Lp = L;
    Lp.swiglu_limit = kLimit;
    // a share armed before its plan: the card waits until the plan is raised, as a layer's share waits while the head runs
    const auto share = [&](int64_t n_tok, int64_t k, int64_t gy, const int32_t* ids, const int32_t* kind) {
        if (!peer.arm(Lp, h_x, n_tok, k, gy, err)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(100)) {
        }
        return peer.raise(0, ids, kind, err) && peer.finish(nullptr, err);
    };
    bool same = true;
    for (int n = 1; n <= 6; ++n)
        for (int64_t gy : {(int64_t) 1, (int64_t) 3, (int64_t) n}) {   // the groups side by side do not change a row
            int32_t ids[8] = {}, kind[8] = {};
            for (int i = 0; i < n; ++i) {
                ids[n - 1 - i] = (i * 3) % NB;   // landing in rows other than their order
                kind[n - 1 - i] = 2;
            }
            std::memset(h_rows, 0, (size_t) n * H * sizeof(float));
            if (!share(1, n, gy, ids, kind)) {
                std::printf("FAIL: share: %s\n", err.c_str());
                ++g_fail;
                return;
            }
            for (int i = 0; i < n; ++i)
                same = same && !std::memcmp(h_rows + (size_t) (n - 1 - i) * H, main_rows.data() + (size_t) ((i * 3) % NB) * H, (size_t) H * sizeof(float));
        }
    check(same, "the second card's rows differ from the main card's");
    std::printf("%-7s/%-7s second card vs main card, shares of 1..6, 1 / 3 / all groups side by side: %s\n", nm(gu), nm(d),
                same ? "bitwise same" : "DIFFER");

    // a window of three rows whose last row is the main card's activation: its entries give the main card's rows, in
    // whatever entries of the window they sit; an entry of another row, or a share raised with nothing to do, writes
    // no row
    {
        constexpr int kTok = 3, kK = 2;
        const int32_t ids[kTok * kK] = {5, 1, 0, 7, 6, 2};
        const int32_t kind[kTok * kK] = {0, 0, 0, 0, 2, 2};
        for (int i = 0; i < kTok * kK * H; ++i) h_rows[i] = -1.0f;
        bool ok = share(kTok, kK, 2, ids, kind);
        ok = ok && !std::memcmp(h_rows + (size_t) 4 * H, main_rows.data() + (size_t) 6 * H, (size_t) H * sizeof(float)) &&
             !std::memcmp(h_rows + (size_t) 5 * H, main_rows.data() + (size_t) 2 * H, (size_t) H * sizeof(float));
        for (int i = 0; i < 4 * H; ++i) ok = ok && h_rows[i] == -1.0f;
        for (int i = 0; i < kTok * kK * H; ++i) h_rows[i] = -1.0f;
        ok = ok && share(kTok, kK, 2, ids, nullptr);
        for (int i = 0; i < kTok * kK * H; ++i) ok = ok && h_rows[i] == -1.0f;
        check(ok, "a window's entries, or a share with nothing to do");
        std::printf("%-7s/%-7s a window's last row against the main card, an empty share: %s\n", nm(gu), nm(d), ok ? "bitwise same" : "WRONG");
    }

    // Cross the 256-word plan copy boundary, then shrink again. A repeated expert at the
    // two ends of the window must reach both host rows and leave all other rows alone.
    for (int k : {14, 16, 1}) {
        int32_t ids[max_rows] = {}, kind[max_rows] = {};
        const int last = 3 * k - 1;
        ids[0] = ids[last] = 3;
        kind[0] = kind[last] = 2;
        std::fill_n(h_rows, max_rows * H, -1.0f);
        bool ok = share(3, k, 1, ids, kind);
        for (int j : {0, last})
            ok = ok && !std::memcmp(h_rows + j * H, main_rows.data() + 3 * H, H * sizeof(float));
        for (int j = 1; j < max_rows; ++j)
            if (j != last)
                for (int i = 0; i < H; ++i) ok = ok && h_rows[j * H + i] == -1.0f;
        check(ok, "resizing a sparse peer plan");
    }

    // experts fetched into scratch slots for one share (kind 3) beside the ones the card holds (kind 2): the main card's
    // rows in the entries that name them, whatever slot each landed in, one fetched expert serving two rows; the slots
    // are free again for the next share
    {
        constexpr int kTok = 3, kK = 2;
        struct Round {
            int32_t ids[kTok * kK], kind[kTok * kK];
            std::vector<int> fetch;
        };
        const Round rounds[] = {{{5, 1, 0, 7, 5, 2}, {3, 2, 0, 0, 3, 2}, {5}},
                                {{6, 3, 0, 7, 4, 2}, {3, 2, 0, 0, 3, 3}, {2, 6, 4}}};
        bool ok = true;
        for (const Round& rd : rounds) {
            for (int i = 0; i < kTok * kK * H; ++i) h_rows[i] = -1.0f;
            ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err);
            for (int e : rd.fetch) ok = ok && peer.fetch(e, pinned + slot * (size_t) e, L.bytes) != nullptr;
            ok = ok && peer.raise(0, rd.ids, rd.kind, err) && peer.run_fetched(err) && peer.finish(nullptr, err);
            for (int r : {0, 1, 4, 5})   // rows 0 and 2 of the window are the main card's activation
                ok = ok && !std::memcmp(h_rows + (size_t) r * H, main_rows.data() + (size_t) rd.ids[r] * H, (size_t) H * sizeof(float));
            for (int i = 2 * H; i < 4 * H; ++i) ok = ok && h_rows[i] == -1.0f;
        }
        check(ok, "experts fetched into scratch slots");
        std::printf("%-7s/%-7s experts fetched into scratch slots beside held ones, against the main card: %s\n", nm(gu), nm(d),
                    ok ? "bitwise same" : (err.empty() ? "WRONG" : err.c_str()));
    }

    // an exchange in pieces as the tier queues them, landed by its mark: slot 0's bytes out, the next blob's in; then
    // slot 0 gets its own blob back the same way
    {
        uint8_t *out = nullptr, *back = nullptr;
        ck(cudaHostAlloc((void**) &out, L.bytes, cudaHostAllocPortable), "out");
        ck(cudaHostAlloc((void**) &back, L.bytes, cudaHostAllocPortable), "back");
        constexpr uint64_t kPiece = 1ull << 20;
        const auto exchange = [&](uint8_t* to, const uint8_t* from) {
            for (uint64_t off = 0; off < L.bytes; off += kPiece) peer.slot_out(0, to, off, std::min<uint64_t>(kPiece, L.bytes - off));
            for (uint64_t off = 0; off < L.bytes; off += kPiece) peer.slot_in(0, from, off, std::min<uint64_t>(kPiece, L.bytes - off));
            return peer.read_until(peer.mark_in(), err);
        };
        std::memcpy(stage, blob[1].data(), L.bytes);
        bool ok = exchange(out, stage) && !std::memcmp(out, blob[0].data(), L.bytes);
        std::memcpy(stage, blob[0].data(), L.bytes);
        ok = ok && exchange(back, stage) && !std::memcmp(back, blob[1].data(), L.bytes);
        check(ok, "an exchange's bytes out or in");
        std::printf("%-7s/%-7s exchange in pieces, landed by its mark: %s\n", nm(gu), nm(d), ok ? "ok" : "WRONG");
        cudaFreeHost(out);
        cudaFreeHost(back);
    }

    if (bench) {
        uint8_t* out = nullptr;
        ck(cudaHostAlloc((void**) &out, L.bytes, cudaHostAllocPortable), "out");
        for (const bool copying : {false, true})
            for (int n : {1, 2, 3, 4, 6})
                for (int64_t gy : {(int64_t) n, (int64_t) 3}) {
                    if (copying && gy != n) continue;
                    int32_t ids[8] = {}, kind[8] = {};
                    for (int i = 0; i < n; ++i) { ids[i] = i; kind[i] = 2; }
                    std::vector<double> us;
                    for (int it = 0; it < 201; ++it) {
                        // the last slot's bytes out and the same bytes back in: a slot swap's copies, the slot unchanged
                        if (copying) peer.exchange_slot(NB - 1, out, stage, L.bytes);
                        peer.arm(Lp, h_x, 1, n, gy, err);
                        const auto tw = std::chrono::steady_clock::now();
                        while (std::chrono::steady_clock::now() - tw < std::chrono::microseconds(100)) {
                        }
                        const auto t0 = std::chrono::steady_clock::now();
                        peer.raise(0, ids, kind, err);
                        peer.finish(nullptr, err);
                        if (it > 0) us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                        if (copying) peer.read_wait(err);
                    }
                    std::sort(us.begin(), us.end());
                    const double med = us[us.size() / 2];
                    std::printf("bench second card %s/%s share of %d (%lld side by side)%s, plan to rows in host memory: %.1f us/call (p90 %.1f), %.1f MB read, %.0f GB/s (weights only)\n",
                                nm(gu), nm(d), n, (long long) gy, copying ? " behind a slot copy" : "", med, us[us.size() * 9 / 10],
                                (double) n * (double) L.bytes / 1e6, (double) n * (double) L.bytes / (med * 1e3));
                }
        // experts fetched over the card's own link for a share, from the fetch to their rows in host memory
        for (int nf : {1, 2}) {
            int32_t ids[8] = {}, kind[8] = {};
            for (int i = 0; i < nf; ++i) { ids[i] = i; kind[i] = 3; }
            std::vector<double> us;
            for (int it = 0; it < 201; ++it) {
                peer.arm(Lp, h_x, 1, nf, nf, err);
                const auto tw = std::chrono::steady_clock::now();
                while (std::chrono::steady_clock::now() - tw < std::chrono::microseconds(100)) {
                }
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < nf; ++i) peer.fetch(i, pinned + slot * (size_t) i, L.bytes);
                peer.raise(0, ids, kind, err);
                peer.run_fetched(err);
                peer.finish(nullptr, err);
                if (it > 0) us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(us.begin(), us.end());
            const double med = us[us.size() / 2];
            std::printf("bench second card %s/%s %d fetched over its link, fetch to rows in host memory: %.1f us/call (p90 %.1f), %.1f MB copied, %.1f GB/s\n",
                        nm(gu), nm(d), nf, med, us[us.size() * 9 / 10], (double) nf * (double) L.bytes / 1e6,
                        (double) nf * (double) L.bytes / (med * 1e3));
        }
        cudaFreeHost(out);
    }

    // Direct P2P output scatter + GPU-to-GPU completion signal into device 0 VRAM (when P2P is available).
    {
        auto* p2p_rows = dalloc<float>((size_t) 8 * H);
        auto* p2p_join = dalloc<uint32_t>(16);
        ck(cudaMemset(p2p_rows, 0, (size_t) 8 * H * sizeof(float)), "p2p rows init");
        ck(cudaMemset(p2p_join, 0, 16 * sizeof(uint32_t)), "p2p join init");
        if (peer.enable_p2p_output(0, p2p_rows, p2p_join)) {
            uint32_t seq = 0;
            bool ok = peer.p2p_output() && peer.p2p_signal();
            std::vector<float> got((size_t) 8 * H);
            // Resident-only share: GPU 0 waits directly on p2p_join before peer.finish().
            {
                constexpr int kTok = 3, kK = 2;
                const int32_t ids[kTok * kK] = {5, 1, 0, 7, 6, 2};
                const int32_t kind[kTok * kK] = {0, 0, 0, 0, 2, 2};
                std::vector<float> sent((size_t) kTok * kK * H, -2.0f);
                ck(cudaMemcpy(p2p_rows, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice), "p2p sent");
                const uint32_t sv = ++seq;
                ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err) && peer.raise(0, ids, kind, err, sv);
                kg::wait_word(p2p_join, sv, s);
                ck(cudaMemcpyAsync(got.data(), p2p_rows, (size_t) kTok * kK * H * sizeof(float), cudaMemcpyDeviceToHost, s), "p2p read");
                ck(cudaStreamSynchronize(s), "p2p sync");
                ok = ok && peer.finish(nullptr, err);
                ok = ok && !std::memcmp(got.data() + (size_t) 4 * H, main_rows.data() + (size_t) 6 * H, (size_t) H * sizeof(float)) &&
                     !std::memcmp(got.data() + (size_t) 5 * H, main_rows.data() + (size_t) 2 * H, (size_t) H * sizeof(float));
                for (int i = 0; i < 4 * H; ++i) ok = ok && got[(size_t) i] == -2.0f;
            }
            // Empty share with signal_val == 0 leaves rows and p2p_join untouched.
            {
                constexpr int kTok = 3, kK = 2;
                const int32_t ids[kTok * kK] = {0, 1, 2, 3, 4, 5};
                ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err) && peer.raise(0, ids, nullptr, err, 0u) && peer.finish(nullptr, err);
                uint32_t cur = 0;
                ck(cudaMemcpy(&cur, p2p_join, sizeof(uint32_t), cudaMemcpyDeviceToHost), "p2p join read");
                ok = ok && cur == seq;
            }
            // Resident + fetched and fetched-only shares: signal fires only after run_fetched() lands.
            {
                constexpr int kTok = 3, kK = 2;
                struct Round {
                    int32_t ids[kTok * kK], kind[kTok * kK];
                    std::vector<int> fetch;
                    std::vector<int> active;
                };
                const Round rounds[] = {
                    {{5, 1, 0, 7, 5, 2}, {3, 2, 0, 0, 3, 2}, {5}, {0, 1, 4, 5}},
                    {{7, 0, 1, 2, 7, 3}, {3, 0, 0, 0, 3, 3}, {7, 3}, {0, 4, 5}},
                };
                for (const Round& rd : rounds) {
                    std::vector<float> sent((size_t) kTok * kK * H, -3.0f);
                    ck(cudaMemcpy(p2p_rows, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice), "p2p sent f");
                    const uint32_t sv = ++seq;
                    ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err);
                    for (int e : rd.fetch) ok = ok && peer.fetch(e, pinned + slot * (size_t) e, L.bytes) != nullptr;
                    ok = ok && peer.raise(0, rd.ids, rd.kind, err, sv) && peer.run_fetched(err);
                    kg::wait_word(p2p_join, sv, s);
                    ck(cudaMemcpyAsync(got.data(), p2p_rows, (size_t) kTok * kK * H * sizeof(float), cudaMemcpyDeviceToHost, s), "p2p read f");
                    ck(cudaStreamSynchronize(s), "p2p sync f");
                    ok = ok && peer.finish(nullptr, err);
                    for (int r = 0; r < kTok * kK; ++r) {
                        const bool act = std::find(rd.active.begin(), rd.active.end(), r) != rd.active.end();
                        if (act)
                            ok = ok && !std::memcmp(got.data() + (size_t) r * H, main_rows.data() + (size_t) rd.ids[r] * H, (size_t) H * sizeof(float));
                        else
                            for (int i = 0; i < H; ++i) ok = ok && got[(size_t) r * H + (size_t) i] == -3.0f;
                    }
                }
            }
            if (bench) {
                for (int n : {1, 2, 4, 6}) {
                    int32_t ids[8] = {}, kind[8] = {};
                    for (int i = 0; i < n; ++i) { ids[i] = i; kind[i] = 2; }
                    std::vector<double> us;
                    for (int it = 0; it < 201; ++it) {
                        const uint32_t sv = ++seq;
                        peer.arm(Lp, h_x, 1, n, n, err);
                        const auto tw = std::chrono::steady_clock::now();
                        while (std::chrono::steady_clock::now() - tw < std::chrono::microseconds(100)) {
                        }
                        const auto t0 = std::chrono::steady_clock::now();
                        peer.raise(0, ids, kind, err, sv);
                        kg::wait_word(p2p_join, sv, s);
                        ck(cudaStreamSynchronize(s), "p2p bench sync");
                        if (it > 0) us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                        peer.finish(nullptr, err);
                    }
                    std::sort(us.begin(), us.end());
                    const double med = us[us.size() / 2];
                    std::printf("bench second card %s/%s share of %d (direct P2P + signal), plan to GPU 0 wait_word: %.1f us/call (p90 %.1f), %.1f MB read, %.0f GB/s (weights only)\n",
                                nm(gu), nm(d), n, med, us[us.size() * 9 / 10],
                                (double) n * (double) L.bytes / 1e6, (double) n * (double) L.bytes / (med * 1e3));
                }
            }
            check(ok, "direct P2P scatter + completion signal");
            std::printf("%-7s/%-7s direct P2P scatter + signal (held, empty, fetched): %s\n", nm(gu), nm(d),
                        ok ? "bitwise same" : (err.empty() ? "WRONG" : err.c_str()));
        }
        peer.close();
        cudaFree(p2p_rows);
        cudaFree(p2p_join);
    }
    cudaFreeHost(stage);
    cudaFreeHost(pinned);
    for (void* p : {(void*) blobs, (void*) dx, (void*) xq, (void*) dptr, (void*) dstart, (void*) dng, (void*) ddst, (void*) dtok, (void*) scr, (void*) dout})
        cudaFree(p);
}

void stq_v8_mixed(const float* h_x, float* h_rows, cudaStream_t s) {
    namespace kc = basalt::kernels::cpu;
    constexpr int kP15 = kc::kStqPairTypeBase + 0;    // n=24 (1.50 bpw)
    constexpr int kP175 = kc::kStqPairTypeBase + 2;   // n=28 (1.75 bpw)
    constexpr int kP20 = kc::kStqPairTypeBase + 4;    // n=32 (2.00 bpw)
    constexpr int kP25 = kc::kStqPairTypeBase + 8;    // n=40 (2.50 bpw)
    constexpr int kP30 = kc::kStqPairTypeBase + 12;   // n=48 (3.00 bpw)
    const std::vector<int> gu_types = {kP15, kP175, kP175, kP20, kP20, kP25, kP25, kP30};
    const std::vector<int> d_types = {kP15, kP15, kP20, kP175, kP20, kP20, kP30, kP25};
    std::mt19937 rng(9123);
    std::uniform_int_distribution<int> byte(0, 255);
    const size_t vec_bytes = kc::exl3_vec_bytes(H, FF);

    std::vector<std::vector<uint8_t>> blob(NB);
    std::vector<kg::NativeExpertLayout> lay(NB);
    std::vector<int64_t> slot_sizes(NB);
    size_t max_bytes = 0;
    for (int b = 0; b < NB; ++b) {
        lay[(size_t) b] = kg::exl3_expert_layout(gu_types[(size_t) b], d_types[(size_t) b], H, FF);
        const size_t sz = lay[(size_t) b].bytes;
        slot_sizes[(size_t) b] = (int64_t) sz;
        max_bytes = std::max(max_bytes, sz);
        blob[(size_t) b].resize(sz);
        for (size_t i = 0; i < sz - vec_bytes; ++i) blob[(size_t) b][i] = (uint8_t) byte(rng);
        // finite fp16 scale vectors (suh/svh) at the tail of the blob
        uint16_t* vec = (uint16_t*) (blob[(size_t) b].data() + sz - vec_bytes);
        const size_t n_vec = vec_bytes / 2;
        for (size_t i = 0; i < n_vec; ++i) {
            uint16_t h = f16_bits(0.05f, rng);
            if (byte(rng) & 1) h |= 0x8000u;
            vec[i] = h;
        }
    }

    // Main card reference via exl3_expert_grouped_v8
    const size_t slot = (max_bytes + 255) & ~(size_t) 255;
    auto* blobs = dalloc<uint8_t>(slot * NB);
    for (int b = 0; b < NB; ++b)
        ck(cudaMemcpy(blobs + slot * (size_t) b, blob[(size_t) b].data(), lay[(size_t) b].bytes, cudaMemcpyHostToDevice), "stq blob");
    auto* dx = dalloc<float>(H);
    ck(cudaMemcpy(dx, h_x, H * sizeof(float), cudaMemcpyHostToDevice), "stq x");
    std::vector<unsigned long long> gptr(NB);
    std::vector<int32_t> start(NB + 1), dst(NB), tk(NB, 0), gu_idx(NB), d_idx(NB);
    std::vector<uint32_t> vec_off(NB), dn_off(NB);
    for (int b = 0; b < NB; ++b) {
        gptr[(size_t) b] = (unsigned long long) (blobs + slot * (size_t) b);
        start[(size_t) b] = b;
        dst[(size_t) b] = b;
        vec_off[(size_t) b] = (uint32_t) (lay[(size_t) b].bytes - vec_bytes);
        dn_off[(size_t) b] = (uint32_t) lay[(size_t) b].down_off;
    }
    start[NB] = NB;
    kg::Exl3RateBucket gu_b[16], d_b[16];
    int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
    bool gdone[NB] = {}, ddone[NB] = {};
    for (int g0 = 0; g0 < NB; ++g0) {
        if (!gdone[g0]) {
            const int t = gu_types[(size_t) g0], off = gpos;
            for (int g = g0; g < NB; ++g)
                if (!gdone[g] && gu_types[(size_t) g] == t) { gdone[g] = true; gu_idx[(size_t) gpos++] = g; }
            gu_b[n_gu++] = {t, off, gpos - off, lay[(size_t) g0].up_off};
        }
        if (!ddone[g0]) {
            const int t = d_types[(size_t) g0], off = dpos;
            for (int g = g0; g < NB; ++g)
                if (!ddone[g] && d_types[(size_t) g] == t) { ddone[g] = true; d_idx[(size_t) dpos++] = g; }
            d_b[n_d++] = {t, off, dpos - off, 0};
        }
    }
    auto* dptr = dalloc<unsigned long long>(NB);
    auto* dstart = dalloc<int32_t>(NB + 1);
    auto* dng = dalloc<int32_t>(1);
    auto* ddst = dalloc<int32_t>(NB);
    auto* dtok = dalloc<int32_t>(NB);
    auto* dvec = dalloc<uint32_t>(NB);
    auto* ddn = dalloc<uint32_t>(NB);
    auto* dgui = dalloc<int32_t>(NB);
    auto* ddi = dalloc<int32_t>(NB);
    const int32_t ng = NB;
    ck(cudaMemcpy(dptr, gptr.data(), NB * 8, cudaMemcpyHostToDevice), "stq ptr");
    ck(cudaMemcpy(dstart, start.data(), (NB + 1) * 4, cudaMemcpyHostToDevice), "stq start");
    ck(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice), "stq ng");
    ck(cudaMemcpy(ddst, dst.data(), NB * 4, cudaMemcpyHostToDevice), "stq dst");
    ck(cudaMemcpy(dtok, tk.data(), NB * 4, cudaMemcpyHostToDevice), "stq tok");
    ck(cudaMemcpy(dvec, vec_off.data(), NB * 4, cudaMemcpyHostToDevice), "stq vec");
    ck(cudaMemcpy(ddn, dn_off.data(), NB * 4, cudaMemcpyHostToDevice), "stq dn");
    ck(cudaMemcpy(dgui, gu_idx.data(), NB * 4, cudaMemcpyHostToDevice), "stq gui");
    ck(cudaMemcpy(ddi, d_idx.data(), NB * 4, cudaMemcpyHostToDevice), "stq di");
    auto* scr = dalloc<uint8_t>(kg::exl3_expert_scratch_bytes(NB, H, FF));
    auto* dout = dalloc<float>((size_t) NB * H);
    kg::exl3_expert_grouped_v8(H, FF, dptr, dstart, dng, ddst, dtok, dvec, ddn, dgui, gu_b, n_gu, ddi, d_b, n_d,
                               NB, dx, scr, dout, s, kLimit);
    ck(cudaStreamSynchronize(s), "stq main");
    std::vector<float> main_rows((size_t) NB * H);
    ck(cudaMemcpy(main_rows.data(), dout, main_rows.size() * sizeof(float), cudaMemcpyDeviceToHost), "stq rows");

    // Second card: PeerExperts with per-expert mixed STQ rates
    basalt::core::PeerExperts peer;
    std::string err;
    int peer_major = 0, peer_minor = 0;
    const bool peer_sm75 = cudaDeviceGetAttribute(&peer_major, cudaDevAttrComputeCapabilityMajor, 1) == cudaSuccess &&
                           cudaDeviceGetAttribute(&peer_minor, cudaDevAttrComputeCapabilityMinor, 1) == cudaSuccess &&
                           peer_major * 10 + peer_minor < 80;
    if (!peer.open_plain(1, 1, NB, H, FF, h_rows, err)) {
        std::printf("FAIL: stq open: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    if (!peer.set_stq_layer(0, gu_types, d_types, err)) {
        std::printf("FAIL: set_stq_layer: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    if (!peer.open_slots(slot_sizes, err) || !peer.open_scratch(4, max_bytes, err)) {
        std::printf("FAIL: stq slots: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    uint8_t* pinned = nullptr;
    ck(cudaHostAlloc((void**) &pinned, slot * NB, cudaHostAllocPortable), "stq pinned");
    for (int b = 0; b < NB; ++b) {
        std::memcpy(pinned + slot * (size_t) b, blob[(size_t) b].data(), lay[(size_t) b].bytes);
        peer.admit(0, b, b);
        check(cudaMemcpy(peer.slot_ptr(b), pinned + slot * (size_t) b, lay[(size_t) b].bytes, cudaMemcpyHostToDevice) == cudaSuccess,
              "stq fill");
    }
    kg::NativeExpertLayout Lp{};
    Lp.swiglu_limit = kLimit;

    // 1. Shares of 1..6 mixed-rate experts landing in non-sequential rows
    bool same = true, share_close = true;
    double share_max_abs = 0.0, share_max_rel = 0.0;
    for (int n = 1; n <= 6; ++n) {
        int32_t ids[8] = {}, kind[8] = {};
        for (int i = 0; i < n; ++i) {
            ids[n - 1 - i] = (i * 3) % NB;
            kind[n - 1 - i] = 2;
        }
        std::memset(h_rows, 0, (size_t) n * H * sizeof(float));
        if (!peer.arm(Lp, h_x, 1, n, n, err) || !peer.raise(0, ids, kind, err) || !peer.finish(nullptr, err)) {
            std::printf("FAIL: stq share: %s\n", err.c_str());
            ++g_fail;
            return;
        }
        for (int i = 0; i < n; ++i) {
            const float* got = h_rows + (size_t) (n - 1 - i) * H;
            const float* ref = main_rows.data() + (size_t) ((i * 3) % NB) * H;
            for (int j = 0; j < H; ++j) {
                if (std::memcmp(got + j, ref + j, sizeof(float)) != 0) same = false;
                const double d = std::fabs((double) got[j] - (double) ref[j]);
                const double refj = std::fabs((double) ref[j]);
                share_max_abs = std::max(share_max_abs, d);
                share_max_rel = std::max(share_max_rel, d / std::max(1e-6, refj));
                share_close = share_close && d < std::max(1e-6, 1e-5 * refj);
            }
        }
    }
    // The sm_75 f16 fallback (2 x m16n8k8) sums 8+8 products where sm_80+ sums 16 in one instruction: last-bit
    // rounding may differ, unlike the integer GSQ-RCO products above (which are bitwise).
    const bool share_ok = peer_sm75 ? share_close : same;
    check(share_ok, "STQ v8 second card rows differ from main card");
    std::printf("STQ-v8 /mixed   second card vs main card, shares of 1..6: %s (max abs %.2e rel %.2e%s)\n",
                same ? "bitwise same" : share_ok ? "equal within f16 rounding" : "DIFFER", share_max_abs,
                share_max_rel, peer_sm75 ? ", sm_75 peer" : "");

    // 2. Multi-token window + empty share + resident & fetched + fetched-only
    {
        constexpr int kTok = 3, kK = 2;
        struct Round {
            int32_t ids[kTok * kK], kind[kTok * kK];
            std::vector<int> fetch;
            std::vector<int> active_rows;
        };
        const Round rounds[] = {
            {{5, 1, 0, 7, 5, 2}, {3, 2, 0, 0, 3, 2}, {5}, {0, 1, 4, 5}},
            {{6, 3, 0, 7, 4, 2}, {3, 2, 0, 0, 3, 3}, {2, 6, 4}, {0, 1, 4, 5}},
            {{7, 0, 1, 2, 7, 3}, {3, 0, 0, 0, 3, 3}, {7, 3}, {0, 4, 5}},   // fetched-only (groups == 0)
        };
        bool ok = true;
        for (const Round& rd : rounds) {
            for (int i = 0; i < kTok * kK * H; ++i) h_rows[i] = -1.0f;
            ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err);
            for (int e : rd.fetch)
                ok = ok && peer.fetch(e, pinned + slot * (size_t) e, lay[(size_t) e].bytes) != nullptr;
            ok = ok && peer.raise(0, rd.ids, rd.kind, err) && peer.run_fetched(err) && peer.finish(nullptr, err);
            for (int r = 0; r < kTok * kK; ++r) {
                const bool act = std::find(rd.active_rows.begin(), rd.active_rows.end(), r) != rd.active_rows.end();
                if (act) {
                    const float* got = h_rows + (size_t) r * H;
                    const float* ref = main_rows.data() + (size_t) rd.ids[r] * H;
                    if (peer_sm75) {
                        for (int i = 0; i < H; ++i)
                            ok = ok && std::fabs((double) got[i] - (double) ref[i]) <
                                           std::max(1e-6, 1e-5 * std::fabs((double) ref[i]));
                    } else {
                        ok = ok && !std::memcmp(got, ref, (size_t) H * sizeof(float));
                    }
                } else {
                    for (int i = 0; i < H; ++i) ok = ok && h_rows[(size_t) r * H + (size_t) i] == -1.0f;
                }
            }
        }
        // Empty share leaves rows untouched
        for (int i = 0; i < kTok * kK * H; ++i) h_rows[i] = -1.0f;
        const int32_t ids0[kTok * kK] = {0, 1, 2, 3, 4, 5};
        ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err) && peer.raise(0, ids0, nullptr, err) && peer.finish(nullptr, err);
        for (int i = 0; i < kTok * kK * H; ++i) ok = ok && h_rows[i] == -1.0f;
        check(ok, "STQ v8 window / fetched / empty share");
        std::printf("STQ-v8 /mixed   window + resident & fetched + fetched-only + empty: %s\n",
                    ok ? "bitwise same" : (err.empty() ? "WRONG" : err.c_str()));
    }

    // 3. Direct P2P output scatter + signal on mixed-rate STQ v8 (held, fetched-only, empty-with-signal)
    {
        auto* p2p_rows = dalloc<float>((size_t) 8 * H);
        auto* p2p_join = dalloc<uint32_t>(16);
        ck(cudaMemset(p2p_rows, 0, (size_t) 8 * H * sizeof(float)), "stq p2p rows init");
        ck(cudaMemset(p2p_join, 0, 16 * sizeof(uint32_t)), "stq p2p join init");
        if (peer.enable_p2p_output(0, p2p_rows, p2p_join)) {
            constexpr int kTok = 3, kK = 2;
            uint32_t seq = 0;
            bool ok = true;
            std::vector<float> got((size_t) kTok * kK * H);
            struct Round {
                int32_t ids[kTok * kK], kind[kTok * kK];
                std::vector<int> fetch;
                std::vector<int> active;
            };
            const Round rounds[] = {
                {{5, 1, 0, 7, 5, 2}, {3, 2, 0, 0, 3, 2}, {5}, {0, 1, 4, 5}},
                {{7, 0, 1, 2, 7, 3}, {3, 0, 0, 0, 3, 3}, {7, 3}, {0, 4, 5}},
            };
            for (const Round& rd : rounds) {
                std::vector<float> sent((size_t) kTok * kK * H, -4.0f);
                ck(cudaMemcpy(p2p_rows, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice), "stq p2p sent");
                const uint32_t sv = ++seq;
                ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err);
                for (int e : rd.fetch)
                    ok = ok && peer.fetch(e, pinned + slot * (size_t) e, lay[(size_t) e].bytes) != nullptr;
                ok = ok && peer.raise(0, rd.ids, rd.kind, err, sv) && peer.run_fetched(err);
                kg::wait_word(p2p_join, sv, s);
                ck(cudaMemcpyAsync(got.data(), p2p_rows, (size_t) kTok * kK * H * sizeof(float), cudaMemcpyDeviceToHost, s), "stq p2p read");
                ck(cudaStreamSynchronize(s), "stq p2p sync");
                ok = ok && peer.finish(nullptr, err);
                for (int r = 0; r < kTok * kK; ++r) {
                    const bool act = std::find(rd.active.begin(), rd.active.end(), r) != rd.active.end();
                    if (act)
                        ok = ok && !std::memcmp(got.data() + (size_t) r * H, main_rows.data() + (size_t) rd.ids[r] * H, (size_t) H * sizeof(float));
                    else
                        for (int i = 0; i < H; ++i) ok = ok && got[(size_t) r * H + (size_t) i] == -4.0f;
                }
            }
            // Empty STQ share with nonzero signal_val still signals without deadlocking.
            const int32_t ids0[kTok * kK] = {0, 1, 2, 3, 4, 5};
            const uint32_t sv = ++seq;
            ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err) && peer.raise(0, ids0, nullptr, err, sv);
            kg::wait_word(p2p_join, sv, s);
            ck(cudaStreamSynchronize(s), "stq p2p empty sync");
            ok = ok && peer.finish(nullptr, err);
            check(ok, "STQ v8 direct P2P scatter + signal");
            std::printf("STQ-v8 /mixed   direct P2P scatter + signal: %s\n",
                        ok ? "bitwise same" : (err.empty() ? "WRONG" : err.c_str()));
        }
        peer.close();
        cudaFree(p2p_rows);
        cudaFree(p2p_join);
    }

    cudaFreeHost(pinned);
    for (void* p : {(void*) blobs, (void*) dx, (void*) dptr, (void*) dstart, (void*) dng, (void*) ddst, (void*) dtok,
                    (void*) dvec, (void*) ddn, (void*) dgui, (void*) ddi, (void*) scr, (void*) dout})
        cudaFree(p);
}

void deferred_to_cpu_transition(float* h_x, float* h_rows, cudaStream_t s) {
    constexpr int kTok = 3, kK = 2, kR = kTok * kK, kExp = 6;
    std::mt19937 rng(701);
    const kg::NativeExpertLayout L = kg::native_expert_layout(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, H, FF);
    const size_t slot = (L.bytes + 255) & ~size_t(255);
    uint8_t* pinned = nullptr;
    ck(cudaHostAlloc(&pinned, (size_t) kExp * slot, cudaHostAllocPortable), "def pinned");
    for (int e = 0; e < kExp; ++e) {
        auto b = random_rows(GGML_TYPE_IQ2_XXS, FF, H, 0.002f, rng);
        auto u = random_rows(GGML_TYPE_IQ2_XXS, FF, H, 0.002f, rng);
        auto d = random_rows(GGML_TYPE_IQ2_XXS, H, FF, 0.0005f, rng);
        b.insert(b.end(), u.begin(), u.end());
        b.insert(b.end(), d.begin(), d.end());
        check(b.size() == L.bytes, "def blob bytes");
        std::memcpy(pinned + (size_t) e * slot, b.data(), L.bytes);
    }
    // Distinct activations for three consecutive layers so premature staging reuse immediately corrupts outputs.
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x_l[3];
    float* d_xl[3] = {};
    for (int l = 0; l < 3; ++l) {
        x_l[l].resize((size_t) kTok * H);
        for (float& v : x_l[l]) v = nd(rng);
        d_xl[l] = dalloc<float>((size_t) kTok * H);
        ck(cudaMemcpy(d_xl[l], x_l[l].data(), x_l[l].size() * sizeof(float), cudaMemcpyHostToDevice), "def xl");
    }
    std::vector<float> cpu_row(H);
    for (int i = 0; i < H; ++i) cpu_row[(size_t) i] = 0.25f * (float) ((i % 17) - 8);
    float* d_x_host = nullptr;
    ck(cudaHostGetDevicePointer((void**) &d_x_host, h_x, 0), "def d_x_host");

    basalt::core::PeerExperts base_peer, p2p_peer;
    std::string err;
    auto open_peer = [&](basalt::core::PeerExperts& p) {
        check(p.open_plain(1, 1, kExp, H, FF, h_rows, err), "def open_plain");
        check(p.open_slots(std::vector<int64_t>(4, (int64_t) L.bytes), err), "def open_slots");
        check(p.open_scratch(2, L.bytes, err), "def open_scratch");
        for (int e = 0; e < 4; ++e) {
            p.admit(0, e, e);
            const basalt::core::OnDevice od(1);
            ck(cudaMemcpy(p.slot_ptr(e), pinned + (size_t) e * slot, L.bytes, cudaMemcpyHostToDevice), "def fill");
        }
    };
    open_peer(base_peer);
    open_peer(p2p_peer);

    auto* p2p_rows = dalloc<float>((size_t) kR * H);
    auto* p2p_join = dalloc<uint32_t>(16);
    auto* d_cap_l0 = dalloc<float>((size_t) kR * H);
    ck(cudaMemset(p2p_join, 0, 16 * sizeof(uint32_t)), "def join zero");
    cudaStream_t s_chk = nullptr;
    ck(cudaStreamCreateWithFlags(&s_chk, cudaStreamNonBlocking), "def chk stream");

    const int32_t ids0[kR] = {0, 1, 2, 4, 3, 5}, ids1[kR] = {2, 5, 1, 4, 0, 3}, ids2[kR] = {3, 0, 4, 2, 1, 5};
    const int32_t k_res[kR] = {2, 2, 0, 0, 2, 0}, k_fet[kR] = {2, 0, 2, 3, 2, 3};
    const int32_t k_cpu[kR] = {2, 0, 2, 0, 0, 2};   // rows 1,3,4 served by CPU/file-backed layer into h_rows
    kg::NativeExpertLayout Lp = L;
    Lp.swiglu_limit = kLimit;

    if (p2p_peer.enable_p2p_output(0, p2p_rows, p2p_join)) {
        uint32_t seq = 0;
        bool ok = true;
        std::vector<float> ref0((size_t) kR * H), ref1((size_t) kR * H), ref2((size_t) kR * H);
        std::vector<float> got0((size_t) kR * H), got1((size_t) kR * H), got2((size_t) kR * H);
        const std::vector<float> sent((size_t) kR * H, -6.0f);
        for (int cyc = 0; cyc < 4; ++cyc) {
            const bool with_fetch = (cyc & 1) != 0;
            const int32_t* k0 = with_fetch ? k_fet : k_res;
            // 1. Host-join mapped-host baseline (finish() every layer).
            auto run_base = [&](const std::vector<float>& xv, const int32_t* ids, const int32_t* kind, bool fet,
                                bool fill_cpu, std::vector<float>& dst) {
                std::memcpy(h_x, xv.data(), xv.size() * sizeof(float));
                std::fill_n(h_rows, (size_t) kR * H, -6.0f);
                ok = ok && base_peer.arm(Lp, h_x, kTok, kK, 2, err);
                if (fet) ok = ok && base_peer.fetch(4, pinned + 4 * slot, L.bytes) != nullptr &&
                              base_peer.fetch(5, pinned + 5 * slot, L.bytes) != nullptr;
                ok = ok && base_peer.raise(0, ids, kind, err) && base_peer.run_fetched(err);
                if (fill_cpu)
                    for (int r : {1, 3, 4}) std::memcpy(h_rows + (size_t) r * H, cpu_row.data(), (size_t) H * 4);
                ok = ok && base_peer.finish(nullptr, err);
                std::memcpy(dst.data(), h_rows, dst.size() * sizeof(float));
            };
            run_base(x_l[0], ids0, k0, with_fetch, false, ref0);
            run_base(x_l[1], ids1, k_cpu, false, true, ref1);
            run_base(x_l[2], ids2, k_res, false, false, ref2);

            // 2. Direct P2P layer 0 with DEFERRED finish -> CPU/file-backed layer 1 -> direct P2P layer 2.
            std::memcpy(h_x, x_l[0].data(), x_l[0].size() * sizeof(float));
            ck(cudaMemcpy(p2p_rows, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice), "def sent0");
            const uint32_t sv0 = ++seq;
            ok = ok && p2p_peer.prepare_for_copy_pump(err) && p2p_peer.arm(Lp, h_x, kTok, kK, 2, err);
            if (with_fetch) ok = ok && p2p_peer.fetch(4, pinned + 4 * slot, L.bytes) != nullptr &&
                                 p2p_peer.fetch(5, pinned + 5 * slot, L.bytes) != nullptr;
            ok = ok && p2p_peer.raise(0, ids0, k0, err, sv0) && p2p_peer.run_fetched(err);
            // GPU 0 waits on p2p_join, consumes layer 0 rows, then immediately overwrites h_x with layer 1's input.
            kg::wait_word(p2p_join, sv0, s);
            ck(cudaMemcpyAsync(d_cap_l0, p2p_rows, (size_t) kR * H * sizeof(float), cudaMemcpyDeviceToDevice, s), "def cap0");
            ck(cudaMemcpyAsync(d_x_host, d_xl[1], (size_t) kTok * H * sizeof(float), cudaMemcpyDeviceToDevice, s), "def reuse hx");
            (void) cudaStreamQuery(s);

            // Transition directly to CPU/file-backed layer 1 WITHOUT calling layer 0's peer.finish():
            // prepare_for_copy_pump() must block until layer 0's pending P2P transfer + signal have landed.
            ok = ok && p2p_peer.prepare_for_copy_pump(err);
            uint32_t join_after_prep = 0;
            ck(cudaMemcpyAsync(&join_after_prep, p2p_join, sizeof(uint32_t), cudaMemcpyDeviceToHost, s_chk), "def chk join");
            ck(cudaStreamSynchronize(s_chk), "def chk sync");
            ok = ok && (join_after_prep == sv0);
            // Sync primary stream (mirrors await_ids) so d_cap_l0 and layer 1's h_x have landed before staging reuse.
            ck(cudaStreamSynchronize(s), "def sync l0");
            ck(cudaMemcpy(got0.data(), d_cap_l0, got0.size() * sizeof(float), cudaMemcpyDeviceToHost), "def got0");

            // Layer 1: CPU/file-backed hybrid layer (signal_val == 0), reusing p2p_rows and h_x.
            ck(cudaMemcpy(p2p_rows, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice), "def sent1");
            std::fill_n(h_rows, (size_t) kR * H, -6.0f);
            ok = ok && p2p_peer.arm(Lp, h_x, kTok, kK, 2, err) && p2p_peer.raise(0, ids1, k_cpu, err, 0u);
            for (int r : {1, 3, 4}) std::memcpy(h_rows + (size_t) r * H, cpu_row.data(), (size_t) H * 4);
            ok = ok && p2p_peer.finish(nullptr, err);
            uint32_t join_after_cpu = 0;
            ck(cudaMemcpy(&join_after_cpu, p2p_join, sizeof(uint32_t), cudaMemcpyDeviceToHost), "def cpu join");
            ok = ok && (join_after_cpu == sv0);
            ck(cudaMemcpy(got1.data(), p2p_rows, got1.size() * sizeof(float), cudaMemcpyDeviceToHost), "def got1");
            for (int r : {1, 3, 4}) std::memcpy(got1.data() + (size_t) r * H, h_rows + (size_t) r * H, (size_t) H * 4);

            // Layer 2: back to direct P2P with signal sv2, drained as in end_window().
            std::memcpy(h_x, x_l[2].data(), x_l[2].size() * sizeof(float));
            ck(cudaMemcpy(p2p_rows, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice), "def sent2");
            const uint32_t sv2 = ++seq;
            ok = ok && p2p_peer.prepare_for_copy_pump(err) && p2p_peer.arm(Lp, h_x, kTok, kK, 2, err) &&
                 p2p_peer.raise(0, ids2, k_res, err, sv2);
            kg::wait_word(p2p_join, sv2, s);
            ck(cudaMemcpyAsync(got2.data(), p2p_rows, got2.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "def got2");
            ck(cudaStreamSynchronize(s), "def sync l2");
            ok = ok && p2p_peer.finish(nullptr, err);

            ok = ok && !std::memcmp(got0.data(), ref0.data(), ref0.size() * sizeof(float)) &&
                 !std::memcmp(got1.data(), ref1.data(), ref1.size() * sizeof(float)) &&
                 !std::memcmp(got2.data(), ref2.data(), ref2.size() * sizeof(float));
        }
        check(ok, "deferred P2P -> CPU/file transition + staging reuse wait");
        std::printf("deferred P2P -> CPU/file transition (4 cycles, resident+fetched, staging reuse wait): %s\n",
                    ok ? "bitwise same" : (err.empty() ? "WRONG" : err.c_str()));
    }
    base_peer.close();
    p2p_peer.close();
    cudaStreamDestroy(s_chk);
    cudaFreeHost(pinned);
    for (void* p : {(void*) d_xl[0], (void*) d_xl[1], (void*) d_xl[2], (void*) p2p_rows, (void*) p2p_join, (void*) d_cap_l0})
        cudaFree(p);
}

void rejected_p2p_fallback(const float* h_x, float* h_rows, cudaStream_t s) {
    std::mt19937 rng(913);
    const kg::NativeExpertLayout L = kg::native_expert_layout(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, H, FF);
    auto blob = random_rows(GGML_TYPE_IQ2_XXS, FF, H, 0.002f, rng);
    auto up = random_rows(GGML_TYPE_IQ2_XXS, FF, H, 0.002f, rng);
    auto dn = random_rows(GGML_TYPE_IQ2_XXS, H, FF, 0.0005f, rng);
    blob.insert(blob.end(), up.begin(), up.end());
    blob.insert(blob.end(), dn.begin(), dn.end());
    check(blob.size() == L.bytes, "rejected fallback blob bytes");

    auto* d_blob = dalloc<uint8_t>(L.bytes);
    auto* dx = dalloc<float>(H);
    auto* xq = dalloc<uint8_t>((size_t) (H / 32) * 36);
    auto* dptr = dalloc<unsigned long long>(1);
    auto* dstart = dalloc<int32_t>(2);
    auto* dng = dalloc<int32_t>(1);
    auto* ddst = dalloc<int32_t>(1);
    auto* dtok = dalloc<int32_t>(1);
    auto* scr = dalloc<uint8_t>(kg::native_expert_scratch_bytes(L, 2));
    auto* dout = dalloc<float>(H);
    ck(cudaMemcpy(d_blob, blob.data(), L.bytes, cudaMemcpyHostToDevice), "rej blob");
    ck(cudaMemcpy(dx, h_x, (size_t) H * sizeof(float), cudaMemcpyHostToDevice), "rej x");
    kg::quantize_q8_1_rows(dx, 1, H, xq, s);
    const unsigned long long ptr0 = (unsigned long long) d_blob;
    const int32_t st0[2] = {0, 1}, ng0 = 1, zero = 0;
    ck(cudaMemcpy(dptr, &ptr0, sizeof(ptr0), cudaMemcpyHostToDevice), "rej ptr");
    ck(cudaMemcpy(dstart, st0, sizeof(st0), cudaMemcpyHostToDevice), "rej start");
    ck(cudaMemcpy(dng, &ng0, sizeof(ng0), cudaMemcpyHostToDevice), "rej ng");
    ck(cudaMemcpy(ddst, &zero, sizeof(zero), cudaMemcpyHostToDevice), "rej dst");
    ck(cudaMemcpy(dtok, &zero, sizeof(zero), cudaMemcpyHostToDevice), "rej tok");
    kg::native_expert_grouped_clamped(L, kLimit, dptr, dstart, dng, ddst, dtok, 1, 1, xq, scr, dout, s);
    std::vector<float> ref_row(H);
    ck(cudaMemcpyAsync(ref_row.data(), dout, (size_t) H * sizeof(float), cudaMemcpyDeviceToHost, s), "rej ref");
    ck(cudaStreamSynchronize(s), "rej ref sync");

    int driver_can = 0;
    (void) cudaDeviceCanAccessPeer(&driver_can, 1, 0);
    (void) cudaGetLastError();
    basalt::core::detail::reject_peer_pair_for_test(1, 0);
    const bool query_rejected = !basalt::core::can_access_peer(1, 0) && !basalt::core::can_access_peer(0, 1);

    basalt::core::PeerExperts peer;
    std::string err;
    check(peer.open_plain(1, 1, 2, H, FF, h_rows, err), "rej open_plain");
    check(peer.open_slots(std::vector<int64_t>(2, (int64_t) L.bytes), err), "rej open_slots");
    void* stage = nullptr;
    ck(cudaHostAlloc(&stage, L.bytes, cudaHostAllocPortable), "rej stage");
    std::memcpy(stage, blob.data(), L.bytes);
    peer.admit(0, 0, 0);
    {
        const basalt::core::OnDevice od(1);
        ck(cudaMemcpy(peer.slot_ptr(0), stage, L.bytes, cudaMemcpyHostToDevice), "rej fill");
    }

    auto* p2p_rows = dalloc<float>((size_t) 2 * H);
    auto* p2p_join = dalloc<uint32_t>(16);
    std::vector<float> sent((size_t) 2 * H, -9.0f);
    ck(cudaMemcpy(p2p_rows, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice), "rej sent");
    ck(cudaMemset(p2p_join, 0, 16 * sizeof(uint32_t)), "rej join zero");

    const bool enabled = peer.enable_p2p_output(0, p2p_rows, p2p_join);
    const bool p2p_off = !enabled && !peer.p2p_output() && !peer.p2p_signal();
    bool stayed_disabled = true;
    if (driver_can) {
        const basalt::core::OnDevice od(1);
        // A buggy enable_p2p_output() that re-enables P2P makes this return cudaErrorPeerAccessAlreadyEnabled.
        const cudaError_t en_err = cudaDeviceEnablePeerAccess(0, 0);
        stayed_disabled = (en_err == cudaSuccess);
        if (en_err == cudaSuccess) {
            ck(cudaDeviceDisablePeerAccess(0), "rej re-disable peer access");
        } else {
            (void) cudaGetLastError();
        }
    }

    for (int i = 0; i < 2 * H; ++i) h_rows[i] = -2.0f;
    kg::NativeExpertLayout Lp = L;
    Lp.swiglu_limit = kLimit;
    const int32_t ids[2] = {0, 1}, kind[2] = {2, 0};
    bool ok = peer.arm(Lp, h_x, 1, 2, 2, err) && peer.raise(0, ids, kind, err, 7u) && peer.finish(nullptr, err);
    ok = ok && !std::memcmp(h_rows, ref_row.data(), (size_t) H * sizeof(float));
    for (int i = 0; i < H; ++i) ok = ok && h_rows[H + i] == -2.0f;

    std::vector<float> check_p2p((size_t) 2 * H);
    uint32_t check_join = 1;
    ck(cudaMemcpy(check_p2p.data(), p2p_rows, check_p2p.size() * sizeof(float), cudaMemcpyDeviceToHost), "rej check rows");
    ck(cudaMemcpy(&check_join, p2p_join, sizeof(check_join), cudaMemcpyDeviceToHost), "rej check join");
    bool p2p_untouched = (check_join == 0u);
    for (float v : check_p2p) p2p_untouched = p2p_untouched && (v == -9.0f);

    const bool all_ok = query_rejected && p2p_off && stayed_disabled && ok && p2p_untouched;
    check(all_ok, "rejected-pair mapped-host fallback");
    std::printf("rejected-pair fallback (driver_can=%d, query_rej=%d, p2p=%d, stayed_disabled=%d, untouched=%d): %s\n",
                driver_can, (int) query_rejected, (int) enabled, (int) stayed_disabled, (int) p2p_untouched,
                all_ok ? "bitwise same" : (err.empty() ? "WRONG" : err.c_str()));

    peer.close();
    cudaFreeHost(stage);
    for (void* p : {(void*) d_blob, (void*) dx, (void*) xq, (void*) dptr, (void*) dstart, (void*) dng, (void*) ddst,
                    (void*) dtok, (void*) scr, (void*) dout, (void*) p2p_rows, (void*) p2p_join})
        cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && !std::strcmp(argv[1], "--bench");
    int n = 0;
    ck(cudaGetDeviceCount(&n), "devices");
    if (n < 2) {
        std::printf("ds41_peer_parity: one card, nothing to compare\n");
        return 0;
    }
    float* h_x = nullptr;
    float* h_rows = nullptr;
    // three rows: the main card's activation, another, and the first again (a window's rows)
    ck(cudaHostAlloc((void**) &h_x, 3 * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "x");
    ck(cudaHostAlloc((void**) &h_rows, max_rows * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "rows");
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int i = 0; i < 2 * H; ++i) h_x[i] = nd(rng);
    std::memcpy(h_x + 2 * H, h_x, H * sizeof(float));
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    // the format pairs a GSQ-RCO pack mixes, and NVFP4
    const int pairs[][2] = {{GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_M},   {GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M},
                            {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS}, {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ1_M},
                            {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS},  {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS},
                            {GGML_TYPE_NVFP4, GGML_TYPE_NVFP4}};
    for (const auto& p : pairs) one_pair(p[0], p[1], bench, h_x, h_rows, s);
    stq_v8_mixed(h_x, h_rows, s);
    deferred_to_cpu_transition(h_x, h_rows, s);
    rejected_p2p_fallback(h_x, h_rows, s);
    cudaStreamDestroy(s);
    cudaFreeHost(h_x);
    cudaFreeHost(h_rows);
    std::printf(g_fail ? "ds41_peer_parity: FAILED\n" : "ds41_peer_parity: ok\n");
    return g_fail ? 1 : 0;
}
