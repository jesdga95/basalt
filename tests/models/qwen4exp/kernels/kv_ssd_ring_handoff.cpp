// tests/models/qwen4exp/kernels/kv_ssd_ring_handoff.cpp
// --kv-ssd: a prompt chunk writes through the prompt path's own ring and hands the block it ends in back to the
// slot's small ring (prefill/qsa.cpp).  This replays that sequence on the host against one KvSsdTier:
//   decode leaves complete blocks unflushed in the slot's ring (a chat's second turn), a chunk starts and ends
//   inside a block, a one-token chunk stays inside one block (committed does not move), decode goes on after.
// Every written cell must read back bit for bit (read_blocks_split_host: SSD / RAM L2 + the slot's ring), in INT8 (codes
// and scales apart) and NVFP4 (144-byte rows with their scales inline).
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

constexpr int64_t kPage = 4, kHeads = 2, kDim = 256, kGroups = kDim / 64;

uint8_t code(int64_t pos, int64_t h, int64_t d, bool v) {
    uint32_t x = (uint32_t) (pos * 2654435761u + (uint32_t) (h * 977 + d * 31 + (v ? 7 : 0)));
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return (uint8_t) (x & 0xFF);
}
uint16_t scale(int64_t pos, int64_t h, int64_t g, bool v) {
    return (uint16_t) (0x2100 + ((pos * 7 + h * 3 + g + (v ? 11 : 0)) & 0x3FF));
}

// a row's bytes: INT8 256 codes, NVFP4 8 block_q4_0 slots of 18 B
int64_t row_bytes(const k::KvSsdHostRing& r) { return (int64_t) r.half_bytes / (kHeads * kPage); }

// the layout prefill's appends and decode's append write (kernels_body.inc, kv_q4.cu): row (block % ring * 2 + head) * 4
// + cell
void write_cell(const k::KvSsdHostRing& r, int64_t pos) {
    const int64_t hb = (pos / kPage) % r.blocks, rb = row_bytes(r);
    for (int64_t h = 0; h < kHeads; ++h) {
        const int64_t row = (hb * kHeads + h) * kPage + pos % kPage;
        for (int64_t d = 0; d < rb; ++d) {
            r.k[row * rb + d] = code(pos, h, d, false);
            r.v[row * rb + d] = code(pos, h, d, true);
        }
        if (r.k_scale == nullptr) continue;
        for (int64_t g = 0; g < kGroups; ++g) {
            r.k_scale[row * kGroups + g] = scale(pos, h, g, false);
            r.v_scale[row * kGroups + g] = scale(pos, h, g, true);
        }
    }
}

// what prefill/qsa.cpp does for one QSA layer and chunk [p0, p0 + T)
bool chunk(k::KvSsdTier& tier, const k::KvSsdHostRing& big, int64_t p0, int64_t T) {
    if (p0 / kPage > tier.committed_blocks() && !tier.flush_committed(p0 / kPage, false, true)) return false;
    if (p0 % kPage != 0) k::kv_ssd_ring_copy_block(tier.write_ring_host(), big, p0 / kPage);
    for (int64_t pos = p0; pos < p0 + T; ++pos) write_cell(big, pos);
    if (!tier.flush_committed_from(big, (p0 + T) / kPage, false, true)) return false;
    if ((p0 + T) % kPage != 0) k::kv_ssd_ring_copy_block(big, tier.write_ring_host(), (p0 + T) / kPage);
    return true;
}

// decode: one cell into the slot's ring, then the batched (unforced) flush of the committed cells
bool decode(k::KvSsdTier& tier, int64_t pos) {
    write_cell(tier.write_ring_host(), pos);
    return tier.flush_committed((pos + 1) / kPage, true, false);
}

}  // namespace

// one layout's replay; 0 on success
static int run(k::KvSsdLayout lay, const char* name) {
    const int64_t n_blocks = 512;
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, 64, 16, lay, &err)) {
        std::fprintf(stderr, "%s init: %s\n", name, err.c_str());
        return 1;
    }
    k::KvHostPools small_dev, big_dev;
    k::KvSsdHostRing small, big;
    void *small_base = nullptr, *big_base = nullptr;
    if (!k::kv_ssd_ring_alloc(96, lay, small_dev, small, small_base) ||
        !k::kv_ssd_ring_alloc(40, lay, big_dev, big, big_base)) {
        std::fprintf(stderr, "%s ring alloc failed\n", name);
        return 1;
    }
    tier.attach_write_ring(small_dev, small.k, small.v, small.k_scale, small.v_scale);

    bool ok = true;
    int64_t pos = 0;
    for (; pos < 74; ++pos) ok = ok && decode(tier, pos);           // first turn: 18 blocks + 2 cells, some unflushed
    const int64_t left = 74 / kPage - tier.committed_blocks();
    std::printf("%s after decode: committed %lld, %lld complete blocks unflushed in the slot's ring\n", name,
                (long long) tier.committed_blocks(), (long long) left);
    ok = ok && left > 0;
    ok = ok && chunk(tier, big, 74, 51);                                  // starts and ends inside a block: [74, 125)
    const int64_t before = tier.committed_blocks();
    ok = ok && chunk(tier, big, 125, 1);                                  // T = 1 inside block 31: committed stays
    ok = ok && tier.committed_blocks() == before;
    ok = ok && chunk(tier, big, 126, 150);                                // a chunk that wraps the big ring: [126, 276)
    for (pos = 276; pos < 300; ++pos) ok = ok && decode(tier, pos);  // decode on after the prompt
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: a flush or a committed count went wrong\n", name);
        return 1;
    }

    const int64_t nb = (pos + kPage - 1) / kPage, rb = row_bytes(big);
    std::vector<uint8_t> kq((size_t) nb * lay.half_bytes), vq((size_t) nb * lay.half_bytes);
    std::vector<uint16_t> ks((size_t) nb * 32), vs((size_t) nb * 32);
    if (!tier.read_blocks_split_host(0, nb, kq.data(), vq.data(), lay.has_scales ? ks.data() : nullptr,
                                     lay.has_scales ? vs.data() : nullptr)) {
        std::fprintf(stderr, "FAIL %s: read back\n", name);
        return 1;
    }
    int64_t bad = 0;
    for (int64_t p = 0; p < pos; ++p)
        for (int64_t h = 0; h < kHeads; ++h) {
            const int64_t row = ((p / kPage) * kHeads + h) * kPage + p % kPage;
            for (int64_t d = 0; d < rb; ++d)
                bad += kq[row * rb + d] != code(p, h, d, false) || vq[row * rb + d] != code(p, h, d, true);
            if (!lay.has_scales) continue;
            for (int64_t g = 0; g < kGroups; ++g)
                bad += ks[row * kGroups + g] != scale(p, h, g, false) || vs[row * kGroups + g] != scale(p, h, g, true);
        }
    k::kv_ssd_ring_free(big_base);
    tier.shutdown();
    k::kv_ssd_ring_free(small_base);
    if (bad != 0) {
        std::fprintf(stderr, "FAIL %s: %lld values differ in %lld cells\n", name, (long long) bad, (long long) pos);
        return 1;
    }
    std::printf("PASS %s: %lld cells bit for bit through the slot's ring, the prompt path's ring, SSD and RAM L2\n",
                name, (long long) pos);
    return 0;
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("No CUDA device; skipping.\n");
        return 77;
    }
    return run(k::KvSsdLayout::int8(), "int8") | run(k::KvSsdLayout::fp4(), "nvfp4");
}
