// src/core/card_link.cpp - see include/basalt/core/card_link.hpp.
#include "basalt/core/card_link.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

namespace detail {
cudaError_t launch_peer_uva_copy_xor(uint32_t* dst, const uint32_t* src, size_t n_words, uint32_t mask,
                                     cudaStream_t stream);
}  // namespace detail

namespace {

enum class PairState : uint8_t {
    Verified,
    Unavailable,
    Corrupt,
};

enum class WriteState : uint8_t {
    Verified,
    Unavailable,
};

std::mutex g_p2p_mu;
std::map<std::pair<int, int>, PairState> g_pair_state;
std::map<std::pair<int, int>, WriteState> g_write_state;

uint32_t probe_word(uint32_t i, uint32_t seed) {
    uint32_t x = (i + 1u) * 2654435761u ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    return x ^ (x >> 15);
}

void fill_probe_pattern(std::vector<uint32_t>& buf, uint32_t seed) {
    for (uint32_t i = 0; i < (uint32_t) buf.size(); ++i) buf[i] = probe_word(i, seed);
}

bool check_probe_words(const std::vector<uint32_t>& got, const std::vector<uint32_t>& want, uint32_t xor_mask,
                       const char* stage, std::string& reason) {
    size_t bad = 0;
    size_t first_idx = 0;
    uint32_t first_got = 0;
    uint32_t first_want = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const uint32_t exp = want[i] ^ xor_mask;
        if (got[i] != exp) {
            if (bad == 0) {
                first_idx = i;
                first_got = got[i];
                first_want = exp;
            }
            ++bad;
        }
    }
    if (bad == 0) return true;
    char msg[192];
    std::snprintf(msg, sizeof(msg), "%s: %zu/%zu words mismatched (first at [%zu]: got 0x%08x, expected 0x%08x)", stage,
                  bad, got.size(), first_idx, first_got, first_want);
    reason = msg;
    return false;
}

bool verify_peer_link(int a, int b, std::string& reason) {
    constexpr size_t kProbeWords = 16384;   // 64 KiB
    constexpr size_t kProbeBytes = kProbeWords * sizeof(uint32_t);

    uint32_t* d_a = nullptr;
    uint32_t* d_b = nullptr;
    cudaStream_t st_a = nullptr;
    cudaStream_t st_b = nullptr;

    auto cleanup = [&]() {
        if (st_a != nullptr) {
            const OnDevice on_a(a);
            (void) cudaStreamDestroy(st_a);
            st_a = nullptr;
        }
        if (st_b != nullptr) {
            const OnDevice on_b(b);
            (void) cudaStreamDestroy(st_b);
            st_b = nullptr;
        }
        if (d_a != nullptr) {
            const OnDevice on_a(a);
            (void) cudaFree(d_a);
            d_a = nullptr;
        }
        if (d_b != nullptr) {
            const OnDevice on_b(b);
            (void) cudaFree(d_b);
            d_b = nullptr;
        }
        (void) cudaGetLastError();
    };

    auto fail_cuda = [&](const char* stage, cudaError_t err) -> bool {
        reason = std::string(stage) + ": " + cudaGetErrorString(err);
        cleanup();
        return false;
    };

    {
        const OnDevice on_a(a);
        cudaError_t e = cudaMalloc(&d_a, kProbeBytes);
        if (e != cudaSuccess) return fail_cuda("cudaMalloc(src)", e);
        e = cudaStreamCreateWithFlags(&st_a, cudaStreamNonBlocking);
        if (e != cudaSuccess) return fail_cuda("cudaStreamCreateWithFlags(a)", e);
    }
    {
        const OnDevice on_b(b);
        cudaError_t e = cudaMalloc(&d_b, kProbeBytes);
        if (e != cudaSuccess) return fail_cuda("cudaMalloc(dst)", e);
        e = cudaStreamCreateWithFlags(&st_b, cudaStreamNonBlocking);
        if (e != cudaSuccess) return fail_cuda("cudaStreamCreateWithFlags(b)", e);
    }

    std::vector<uint32_t> h_src(kProbeWords);
    std::vector<uint32_t> h_chk(kProbeWords);
    const uint32_t pair_tag = ((uint32_t) (a & 0xff) << 8) | (uint32_t) (b & 0xff);

    // 1. DMA pull (b -> a) via cudaMemcpyPeerAsync
    fill_probe_pattern(h_src, 0x11110001u ^ pair_tag);
    {
        const OnDevice on_b(b);
        cudaError_t e = cudaMemcpyAsync(d_b, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice, st_b);
        if (e == cudaSuccess) e = cudaStreamSynchronize(st_b);
        if (e != cudaSuccess) return fail_cuda("H2D(peer)", e);
    }
    {
        const OnDevice on_a(a);
        cudaError_t e = cudaMemsetAsync(d_a, 0xCD, kProbeBytes, st_a);
        if (e == cudaSuccess) e = cudaMemcpyPeerAsync(d_a, a, d_b, b, kProbeBytes, st_a);
        if (e == cudaSuccess) e = cudaMemcpyAsync(h_chk.data(), d_a, kProbeBytes, cudaMemcpyDeviceToHost, st_a);
        if (e == cudaSuccess) e = cudaStreamSynchronize(st_a);
        if (e != cudaSuccess) return fail_cuda("cudaMemcpyPeerAsync(pull)", e);
    }
    if (!check_probe_words(h_chk, h_src, 0u, "cudaMemcpyPeerAsync pull", reason)) {
        cleanup();
        return false;
    }

    // 2. DMA push (a -> b) via cudaMemcpyPeerAsync
    fill_probe_pattern(h_src, 0x22220002u ^ pair_tag);
    {
        const OnDevice on_b(b);
        cudaError_t e = cudaMemsetAsync(d_b, 0xCD, kProbeBytes, st_b);
        if (e == cudaSuccess) e = cudaStreamSynchronize(st_b);
        if (e != cudaSuccess) return fail_cuda("memset(b)", e);
    }
    {
        const OnDevice on_a(a);
        cudaError_t e = cudaMemcpyAsync(d_a, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice, st_a);
        if (e == cudaSuccess) e = cudaMemcpyPeerAsync(d_b, b, d_a, a, kProbeBytes, st_a);
        if (e == cudaSuccess) e = cudaStreamSynchronize(st_a);
        if (e != cudaSuccess) return fail_cuda("cudaMemcpyPeerAsync(push)", e);
    }
    {
        const OnDevice on_b(b);
        cudaError_t e = cudaMemcpyAsync(h_chk.data(), d_b, kProbeBytes, cudaMemcpyDeviceToHost, st_b);
        if (e == cudaSuccess) e = cudaStreamSynchronize(st_b);
        if (e != cudaSuccess) return fail_cuda("D2H(push)", e);
    }
    if (!check_probe_words(h_chk, h_src, 0u, "cudaMemcpyPeerAsync push", reason)) {
        cleanup();
        return false;
    }

    // 3 & 4. Direct UVA kernel peer read (MRd) and peer write (MWr) when both devices support UVA.
    int uva_a = 0, uva_b = 0;
    const bool have_uva = cudaDeviceGetAttribute(&uva_a, cudaDevAttrUnifiedAddressing, a) == cudaSuccess &&
                          cudaDeviceGetAttribute(&uva_b, cudaDevAttrUnifiedAddressing, b) == cudaSuccess &&
                          uva_a != 0 && uva_b != 0;
    (void) cudaGetLastError();

    if (have_uva) {
        // 3. Kernel on `a` reads peer memory `d_b` and writes local `d_a`
        constexpr uint32_t kReadMask = 0x5A5A5A5Au;
        fill_probe_pattern(h_src, 0x33330003u ^ pair_tag);
        {
            const OnDevice on_b(b);
            cudaError_t e = cudaMemcpyAsync(d_b, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice, st_b);
            if (e == cudaSuccess) e = cudaStreamSynchronize(st_b);
            if (e != cudaSuccess) return fail_cuda("H2D(uva_read)", e);
        }
        {
            const OnDevice on_a(a);
            cudaError_t e = cudaMemsetAsync(d_a, 0xCD, kProbeBytes, st_a);
            if (e == cudaSuccess) e = detail::launch_peer_uva_copy_xor(d_a, d_b, kProbeWords, kReadMask, st_a);
            if (e == cudaSuccess) e = cudaMemcpyAsync(h_chk.data(), d_a, kProbeBytes, cudaMemcpyDeviceToHost, st_a);
            if (e == cudaSuccess) e = cudaStreamSynchronize(st_a);
            if (e != cudaSuccess) return fail_cuda("kernel UVA peer read", e);
        }
        if (!check_probe_words(h_chk, h_src, kReadMask, "kernel UVA peer read", reason)) {
            cleanup();
            return false;
        }

        // 4. Kernel on `a` reads local `d_a` and writes peer memory `d_b`
        constexpr uint32_t kWriteMask = 0xA5A5A5A5u;
        fill_probe_pattern(h_src, 0x44440004u ^ pair_tag);
        {
            const OnDevice on_b(b);
            cudaError_t e = cudaMemsetAsync(d_b, 0xCD, kProbeBytes, st_b);
            if (e == cudaSuccess) e = cudaStreamSynchronize(st_b);
            if (e != cudaSuccess) return fail_cuda("memset(uva_write)", e);
        }
        {
            const OnDevice on_a(a);
            cudaError_t e = cudaMemcpyAsync(d_a, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice, st_a);
            if (e == cudaSuccess) e = detail::launch_peer_uva_copy_xor(d_b, d_a, kProbeWords, kWriteMask, st_a);
            if (e == cudaSuccess) e = cudaStreamSynchronize(st_a);
            if (e != cudaSuccess) return fail_cuda("kernel UVA peer write", e);
        }
        {
            const OnDevice on_b(b);
            cudaError_t e = cudaMemcpyAsync(h_chk.data(), d_b, kProbeBytes, cudaMemcpyDeviceToHost, st_b);
            if (e == cudaSuccess) e = cudaStreamSynchronize(st_b);
            if (e != cudaSuccess) return fail_cuda("D2H(uva_write)", e);
        }
        if (!check_probe_words(h_chk, h_src, kWriteMask, "kernel UVA peer write", reason)) {
            cleanup();
            return false;
        }
    }

    cleanup();
    return true;
}

// Verify only a kernel store from `a` into `b`'s memory. The source is local to `a` and the result is read back on
// `b`; no peer load or peer DMA copy is part of this check.
bool verify_peer_write(int a, int b, std::string& reason) {
    constexpr size_t kProbeWords = 16384;   // 64 KiB
    constexpr size_t kProbeBytes = kProbeWords * sizeof(uint32_t);
    constexpr uint32_t kWriteMask = 0xA5A5A5A5u;

    uint32_t* d_a = nullptr;
    uint32_t* d_b = nullptr;
    auto cleanup = [&]() {
        if (d_a != nullptr) {
            const OnDevice on_a(a);
            (void) cudaFree(d_a);
            d_a = nullptr;
        }
        if (d_b != nullptr) {
            const OnDevice on_b(b);
            (void) cudaFree(d_b);
            d_b = nullptr;
        }
        (void) cudaGetLastError();
    };
    auto fail_cuda = [&](const char* stage, cudaError_t err) -> bool {
        reason = std::string(stage) + ": " + cudaGetErrorString(err);
        cleanup();
        return false;
    };

    std::vector<uint32_t> h_src(kProbeWords), h_chk(kProbeWords);
    const uint32_t pair_tag = ((uint32_t) (a & 0xff) << 8) | (uint32_t) (b & 0xff);
    fill_probe_pattern(h_src, 0x44440004u ^ pair_tag);
    {
        const OnDevice on_a(a);
        cudaError_t e = cudaMalloc(&d_a, kProbeBytes);
        if (e != cudaSuccess) return fail_cuda("cudaMalloc(src)", e);
        e = cudaMemcpy(d_a, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return fail_cuda("H2D(uva_write)", e);
    }
    {
        const OnDevice on_b(b);
        cudaError_t e = cudaMalloc(&d_b, kProbeBytes);
        if (e != cudaSuccess) return fail_cuda("cudaMalloc(dst)", e);
        e = cudaMemset(d_b, 0xCD, kProbeBytes);
        if (e != cudaSuccess) return fail_cuda("memset(uva_write)", e);
    }
    {
        const OnDevice on_a(a);
        cudaError_t e = detail::launch_peer_uva_copy_xor(d_b, d_a, kProbeWords, kWriteMask, nullptr);
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return fail_cuda("kernel UVA peer write", e);
    }
    {
        const OnDevice on_b(b);
        const cudaError_t e = cudaMemcpy(h_chk.data(), d_b, kProbeBytes, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return fail_cuda("D2H(uva_write)", e);
    }
    const bool ok = check_probe_words(h_chk, h_src, kWriteMask, "kernel UVA peer write", reason);
    cleanup();
    return ok;
}

void disable_pair_both_ways_locked(int a, int b) {
    g_write_state.erase({a, b});
    g_write_state.erase({b, a});
    {
        const OnDevice on_a(a);
        (void) cudaDeviceDisablePeerAccess(b);
        (void) cudaGetLastError();
    }
    g_pair_state[{a, b}] = PairState::Corrupt;

    int rev_can = 0;
    const bool rev_supported = cudaDeviceCanAccessPeer(&rev_can, b, a) == cudaSuccess && rev_can != 0;
    (void) cudaGetLastError();
    if (rev_supported) {
        const OnDevice on_b(b);
        (void) cudaDeviceDisablePeerAccess(a);
        (void) cudaGetLastError();
        g_pair_state[{b, a}] = PairState::Corrupt;
    } else {
        g_pair_state[{b, a}] = PairState::Unavailable;
    }
}

bool enable_pair_locked(int from, int to, bool* driver_can) {
    if (driver_can != nullptr) *driver_can = false;
    if (from < 0 || to < 0 || from == to) return false;

    const auto it = g_pair_state.find({from, to});
    if (it != g_pair_state.end()) {
        if (driver_can != nullptr) *driver_can = it->second != PairState::Unavailable;
        return it->second == PairState::Verified;
    }

    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
        (void) cudaGetLastError();
        g_pair_state[{from, to}] = PairState::Unavailable;
        return false;
    }
    if (driver_can != nullptr) *driver_can = true;

    {
        const OnDevice on_from(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            (void) cudaGetLastError();
            g_pair_state[{from, to}] = PairState::Unavailable;
            return false;
        }
        if (e != cudaSuccess) (void) cudaGetLastError();
    }

    std::string reason;
    if (!verify_peer_link(from, to, reason)) {
        disable_pair_both_ways_locked(from, to);
        // iommu=pt acts on this kernel's own IOMMU; a guest without one has its cards translated by the host
        const char* hint = platform::iommu_in_use()
                               ? "the kernel option iommu=pt can fix the link"
                               : "in a virtual machine, the host must map each card's memory for the other";
        basalt::log::warn("basalt",
                          "GPU %d <-> GPU %d: the direct link failed its data check (%s); read/DMA paths use host "
                          "memory (%s)",
                          from, to, reason.c_str(), hint);
        return false;
    }

    g_pair_state[{from, to}] = PairState::Verified;
    return true;
}

}  // namespace

bool enable_peer_access_pair(int from, int to) {
    if (from < 0 || to < 0 || from == to) return false;
    std::lock_guard<std::mutex> lk(g_p2p_mu);
    return enable_pair_locked(from, to, nullptr);
}

bool can_access_peer(int from, int to) {
    return enable_peer_access_pair(from, to);
}

bool peer_write_verified(int from, int to) {
    if (from < 0 || to < 0 || from == to) return false;
    std::lock_guard<std::mutex> lk(g_p2p_mu);

    bool full_verified = false;
    const auto full = g_pair_state.find({from, to});
    if (full == g_pair_state.end()) {
        full_verified = enable_pair_locked(from, to, nullptr);
        if (!full_verified && g_pair_state[{from, to}] == PairState::Unavailable) {
            g_write_state[{from, to}] = WriteState::Unavailable;
            return false;
        }
    } else {
        full_verified = full->second == PairState::Verified;
        if (full->second == PairState::Unavailable) {
            g_write_state[{from, to}] = WriteState::Unavailable;
            return false;
        }
    }

    const auto cached = g_write_state.find({from, to});
    if (cached != g_write_state.end()) return cached->second == WriteState::Verified;

    // The full probe failed a read/DMA check (or was never run because peer_read is broken). Re-enable only the
    // write direction and verify a kernel store into the destination's own memory.
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
        (void) cudaGetLastError();
        disable_pair_both_ways_locked(from, to);
        g_write_state[{from, to}] = WriteState::Unavailable;
        return false;
    }
    {
        const OnDevice on_from(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            (void) cudaGetLastError();
            disable_pair_both_ways_locked(from, to);
            g_write_state[{from, to}] = WriteState::Unavailable;
            return false;
        }
        if (e != cudaSuccess) (void) cudaGetLastError();
    }

    std::string reason;
    if (!verify_peer_write(from, to, reason)) {
        disable_pair_both_ways_locked(from, to);
        g_write_state[{from, to}] = WriteState::Unavailable;
        return false;
    }
    g_write_state[{from, to}] = WriteState::Verified;
    if (!full_verified)
        basalt::log::info("basalt", "GPU %d -> GPU %d: kernel peer write verified; read paths remain disabled", from, to);
    return true;
}

int enable_peer_access(int n, int& tried) {
    tried = 0;
    if (n <= 1) return 0;
    int pairs = 0;
    std::lock_guard<std::mutex> lk(g_p2p_mu);
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            if (a == b) continue;
            bool driver_can = false;
            (void) enable_pair_locked(a, b, &driver_can);
            if (driver_can) ++tried;
        }
    }
    // counted at the end: a pair whose second direction fails the probe loses both
    for (const auto& [pair, state] : g_pair_state)
        if (state == PairState::Verified && pair.first < n && pair.second < n) ++pairs;
    return pairs;
}

namespace detail {
void reject_peer_pair_for_test(int a, int b) {
    if (a < 0 || b < 0 || a == b) return;
    std::lock_guard<std::mutex> lk(g_p2p_mu);
    auto reject = [](int from, int to) {
        const auto it = g_pair_state.find({from, to});
        const auto wt = g_write_state.find({from, to});
        const bool access_on = (it != g_pair_state.end() && it->second == PairState::Verified) ||
                               (wt != g_write_state.end() && wt->second == WriteState::Verified);
        if (access_on) {
            const OnDevice on_from(from);
            (void) cudaDeviceDisablePeerAccess(to);
            (void) cudaGetLastError();
        }
        g_pair_state[{from, to}] = PairState::Corrupt;
        g_write_state[{from, to}] = WriteState::Unavailable;
    };
    reject(a, b);
    reject(b, a);
}
}  // namespace detail

// A single timed burst can read a link that is still in a low-power state, or sharing DMA, far too low.  Such a disturbance
// only ever slows a copy: nothing makes a correctly timed copy faster than the link carries.  So 1 GiB is copied as four
// bursts of 256 MiB, timed one by one, and the fastest is the link's figure.  One round is not enough on a link that is
// still stepping up from a low-power state: at the low speed a whole round is over before the link reaches its top speed,
// and the low figure then sizes the whole session.  Rounds repeat while a round's
// best moves by more than a tenth either way (rising: still stepping up; falling: a disturbed copy). A plateau counts
// only after a second of rounds: a link resting at its low speed looks flat for the first rounds, and 16 rounds cap the cost.
double probe_h2d_gbps(std::string* samples, const std::function<void()>& quiet) {
    constexpr size_t kBytes = kLinkProbeBytes;
    constexpr int kBursts = 4;
    constexpr int kMaxRounds = 16;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kBytes) != cudaSuccess) return -1.0;
    if (cudaMalloc(&d, kBytes) != cudaSuccess) {
        cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);   // fault the pages in before timing
    float ms[kBursts] = {};
    // the bursts run back to back on the stream, an event between each two
    cudaEvent_t ev[kBursts + 1];
    int n_ev = 0;
    while (n_ev <= kBursts && cudaEventCreate(&ev[n_ev]) == cudaSuccess) ++n_ev;
    bool ok = n_ev == kBursts + 1;
    bool queued = false;
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    const auto probe_t0 = std::chrono::steady_clock::now();
    bool last = false;
    for (int round = 0; round < kMaxRounds && ok; ++round) {
        if (quiet && (last || round == kMaxRounds - 1)) quiet();
        if (round == 0) {
            // warmup: context up, copy engine primed
            if (cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                queued = true;
            } else {
                ok = false;
            }
        }
        if (ok) ok = cudaEventRecord(ev[0]) == cudaSuccess;
        for (int b = 0; b < kBursts && ok; ++b) {
            ok = cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaEventRecord(ev[b + 1]) == cudaSuccess;
        }
        if (ok) ok = cudaEventSynchronize(ev[kBursts]) == cudaSuccess;
        double round_best = -1.0;
        std::string round_samples;
        for (int b = 0; b < kBursts && ok; ++b) {
            ok = cudaEventElapsedTime(&ms[b], ev[b], ev[b + 1]) == cudaSuccess;
            if (!ok) break;
            const double s = ms[b] > 0.01f ? (double) kBytes / (ms[b] * 1e-3) / 1e9 : -1.0;
            if (s < 0.0) continue;
            round_best = std::max(round_best, s);
            char buf[32];
            std::snprintf(buf, sizeof(buf), " %.1f", s);
            round_samples += buf;
        }
        if (!ok || round_best < 0.0) { ok = false; break; }   // a failed or unread round fails the probe
        if (samples != nullptr) {
            if (samples->empty()) *samples += round_samples.substr(1);
            else { *samples += " |"; *samples += round_samples; }
        }
        const double before = bw;
        bw = std::max(bw, round_best);
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - probe_t0).count();
        if (last) break;
        if (before > 0.0 && round_best >= before * 0.90 && round_best <= before * 1.10 && elapsed_s >= 1.0) {
            if (!quiet) break;
            last = true;
        }
    }
    if (queued && !ok) (void) cudaStreamSynchronize(nullptr);
    for (int i = 0; i < n_ev; ++i) cudaEventDestroy(ev[i]);
    if (!ok) (void) cudaGetLastError();
    cudaFree(d);
    cudaFreeHost(h);
    return ok ? bw : -1.0;
}

uint64_t card_free_bytes(int device) {
    const OnDevice on(device);
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return free_b;
}

}  // namespace basalt::core
