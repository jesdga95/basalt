// tests/core/expert_tier_peer_mirror_test.cpp - automatic non-P2P peer RAM mirror policy: pinned RAM mirror of
// peer-homed experts, seed deduplication, forced live 1-way peer replacements, and PeerShare policy opt-out.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 512, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("expert_tier_peer_mirror_test: need 2 GPUs, skipped\n");
        return 77;
    }
    size_t f1 = 0, t1 = 0;
    const bool mem1_ok = (cudaSetDevice(1) == cudaSuccess && core::gpu_mem_info(&f1, &t1) == cudaSuccess &&
                          cudaSetDevice(0) == cudaSuccess);
    const int64_t f1_mib = (int64_t) (f1 >> 20);
    if (!mem1_ok || f1_mib <= 96) {
        std::printf("expert_tier_peer_mirror_test: insufficient GPU 1 free VRAM, skipped\n");
        return 77;
    }

    int can_01 = 0, can_10 = 0;
    if (cudaDeviceCanAccessPeer(&can_01, 0, 1) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&can_10, 1, 0) != cudaSuccess) {
        cudaGetLastError();
        can_01 = can_10 = 0;
    }
    const bool can_p2p = can_01 != 0 && can_10 != 0;
    platform::HostMemory hm{};
    const uint64_t free_ram = platform::host_available_memory(hm) ? hm.pinnable : 0;

    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_peer_mirror_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * (size_t) blob);
    {
        Lcg r{19};
        for (uint8_t& b : data) b = (uint8_t) (r.next() & 0xff);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
          cudaSuccess);

    // Leave roughly half the experts' VRAM on GPU 1 so plenty of non-peer RAM experts remain for replacement sampling.
    const int64_t half_mib = std::max<int64_t>(2, ((int64_t) kLayers * (kExperts / 2) * (int64_t) blob + (1 << 20) - 1) >> 20);
    const int tight_reserve = (int) (f1_mib - half_mib - 2);

    auto make_spec = [&](const char* nm, int share_max_tokens) {
        core::ExpertTierSpec sp;
        sp.area = "basalt test";
        sp.name = nm;
        sp.n_layers = kLayers;
        sp.n_expert = kExperts;
        sp.top_k = 6;
        sp.admit_uses = 2;
        sp.n_embd = kDim;
        sp.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        sp.path = path;
        sp.fd = fd;
        sp.range = core::FileRange(path, 0, data.size());
        sp.diag_tier_ram = -1;
        sp.diag_tier_vram = kSlots;
        sp.peer_reserve_mib = tight_reserve;
        sp.share_max_tokens = share_max_tokens;
        sp.gpus.mode = program::GpuMode::Peer;
        sp.gpus.cards.resize(2);
        sp.gpus.cards[0].device = 0;
        sp.gpus.cards[1].device = 1;
        return sp;
    };

    auto verify_slots = [&](core::ExpertTier& tp, bool check_seed_dedup) {
        std::vector<uint8_t> buf((size_t) blob);
        int peer_cnt = 0;
        for (int l = 0; l < kLayers; ++l) {
            for (int e = 0; e < kExperts; ++e) {
                const uint8_t* want = data.data() + ((size_t) l * kExperts + (size_t) e) * (size_t) blob;
                const uint8_t* pin = tp.pinned_blob(l, e);
                CHECK(pin != nullptr && std::memcmp(pin, want, (size_t) blob) == 0);
                const core::ExpertTier::Source src = tp.locate(l, e);
                if (src.peer) {
                    if (check_seed_dedup) CHECK(src.dev == nullptr);
                    CHECK(cudaSetDevice(1) == cudaSuccess);
                    CHECK(cudaMemcpy(buf.data(), src.peer, (size_t) blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(cudaSetDevice(0) == cudaSuccess);
                    CHECK(std::memcmp(buf.data(), want, (size_t) blob) == 0);
                    ++peer_cnt;
                }
            }
        }
        CHECK(peer_cnt == kLayers * tp.peer_homes());
    };

    // 1. Automatic policy on share_max_tokens == 0: enables mirroring on eligible non-P2P rigs, stays off on P2P rigs.
    const bool expect_mirror = !can_p2p && free_ram > (20ull << 30);
    {
        core::ExpertTier tp(make_spec("peer-mirror-auto", 0));
        core::LoadPlan pl;
        core::ExpertTier::Reserve rp;
        std::string perr;
        bool okp = tp.open(rp, h_rows, pl, perr);
        if (okp) {
            core::Loader ld;
            okp = ld.run(pl, perr) && tp.attach(perr);
        }
        if (!okp) std::fprintf(stderr, "peer-mirror-auto: %s\n", perr.c_str());
        CHECK(okp);
        CHECK(tp.peer_homes() > 0 && tp.peer_homes() <= kExperts - 12);
        if (can_p2p) {
            CHECK(!tp.peer_ram_mirrored());
            if (okp) {
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < kExperts; ++e)
                        if (tp.locate(l, e).peer) CHECK(tp.pinned_blob(l, e) == nullptr);
            }
            std::printf("expert_tier_peer_mirror_test: P2P available (p2p=1), auto mirror stays off\n");
        } else if (expect_mirror) {
            CHECK(tp.peer_ram_mirrored());
            if (okp && tp.peer_ram_mirrored()) {
                verify_slots(tp, /*check_seed_dedup=*/true);

                std::vector<std::vector<uint8_t>> init_peer((size_t) kLayers, std::vector<uint8_t>((size_t) kExperts, 0));
                std::vector<std::vector<int>> non_peer((size_t) kLayers);
                for (int l = 0; l < kLayers; ++l) {
                    for (int e = 0; e < kExperts; ++e) {
                        if (tp.locate(l, e).peer) init_peer[(size_t) l][(size_t) e] = 1;
                        else non_peer[(size_t) l].push_back(e);
                    }
                    CHECK((int) non_peer[(size_t) l].size() >= 12);
                }

                // 400 mixed warmup steps, then 600 steps excluding the original peer set so peer victims age past
                // kPeerMoveAge (1280 lookups) and 1-way move_to_peer() swaps are guaranteed to replace peer slots.
                Lcg rng{99};
                for (int step = 0; step < 1000; ++step) {
                    tp.begin_token(1);
                    for (int l = 0; l < kLayers; ++l) {
                        const auto& pool = non_peer[(size_t) l];
                        const bool exclude_init = step >= 400 && (int) pool.size() >= 6;
                        int32_t ids[6];
                        int n = 0;
                        while (n < 6) {
                            const int e = exclude_init ? pool[(size_t) (rng.next() % pool.size())]
                                                       : (int) (rng.next() % kExperts);
                            bool dup = false;
                            for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                            if (!dup) ids[n++] = e;
                        }
                        core::ExpertTier::Lookup lk;
                        std::string lerr;
                        CHECK(tp.lookup(l, ids, 6, lk, lerr));
                        tp.promote(l, lk);
                    }
                    tp.pump(-1, core::ExpertTier::kAllPieces);
                }
                tp.settle();

                int replaced_total = 0;
                for (int l = 0; l < kLayers; ++l) {
                    int replaced_l = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        const bool now_peer = tp.locate(l, e).peer != nullptr;
                        if (now_peer && !init_peer[(size_t) l][(size_t) e]) ++replaced_l;
                    }
                    CHECK(replaced_l > 0);
                    replaced_total += replaced_l;
                }
                CHECK(replaced_total > 0);
                verify_slots(tp, /*check_seed_dedup=*/false);
                std::printf("expert_tier_peer_mirror_test: ok (%d/%d peer homes/layer, replaced=%d/%d, offloaded=%lld, p2p=%d)\n",
                            tp.peer_homes(), kExperts, replaced_total, kLayers * tp.peer_homes(), (long long) tp.offloaded(),
                            (int) can_p2p);
            }
        } else {
            std::printf("expert_tier_peer_mirror_test: free RAM below 20 GiB cushion, mirror-on assertions skipped\n");
        }
    }

    // 2. Policy opt-out: models using PeerShare (share_max_tokens > 0) keep peer mirroring disabled.
    {
        auto sp_share = make_spec("peer-mirror-share-off", 32);
        sp_share.peer_reserve_mib = std::max(0, tight_reserve - 32);
        core::ExpertTier tp(sp_share);
        core::LoadPlan pl;
        core::ExpertTier::Reserve rp;
        std::string perr;
        bool okp = tp.open(rp, h_rows, pl, perr);
        if (okp) {
            core::Loader ld;
            okp = ld.run(pl, perr) && tp.attach(perr);
        }
        if (!okp) std::fprintf(stderr, "peer-mirror-share-off: %s\n", perr.c_str());
        CHECK(okp);
        if (okp) {
            CHECK(tp.peer_homes() > 0);
            CHECK(!tp.peer_ram_mirrored());
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e)
                    if (tp.locate(l, e).peer) CHECK(tp.pinned_blob(l, e) == nullptr);
        }
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_peer_mirror_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
