// tests/models/qwen4exp/kernels/kv_ssd_ring_handoff.cpp
// --kv-ssd: a prompt chunk writes through the prompt path's own ring and hands the block it ends in back to the
// slot's small ring (prefill/qsa.cpp).  This replays that sequence on the host against one KvSsdTier:
//   decode leaves complete blocks unflushed in the slot's ring (a chat's second turn), a chunk starts and ends
//   inside a block, a one-token chunk stays inside one block (committed does not move), decode goes on after.
// Every written cell must read back bit for bit (read_blocks_split_host: SSD / RAM L2 + the slot's ring), in INT8 (codes
// and scales apart) and NVFP4 (144-byte rows with their scales inline).
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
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

// Checks one block `blk` in the wrapped pinned host ring (`hb = blk % blocks`) against GPU VRAM slot `blk`.
static bool ring_slot_matches_vram(const k::KvSsdHostRing& ring, const k::KvSsdLayout& lay, int64_t blk,
                                   const uint8_t* d_vk, const uint8_t* d_vv,
                                   const uint16_t* d_vks, const uint16_t* d_vvs) {
    const int64_t hb = blk % ring.blocks;
    const size_t half = lay.half_bytes;
    std::vector<uint8_t> vk(half), vv(half);
    if (cudaMemcpy(vk.data(), d_vk + (size_t) blk * half, half, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(vv.data(), d_vv + (size_t) blk * half, half, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    if (std::memcmp(vk.data(), ring.k + (size_t) hb * half, half) != 0 ||
        std::memcmp(vv.data(), ring.v + (size_t) hb * half, half) != 0)
        return false;
    if (!lay.has_scales) return true;
    std::vector<uint16_t> vks(32), vvs(32);
    if (cudaMemcpy(vks.data(), d_vks + (size_t) blk * 32, k::kKvSsdScaleBytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(vvs.data(), d_vvs + (size_t) blk * 32, k::kKvSsdScaleBytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return std::memcmp(vks.data(), ring.k_scale + (size_t) hb * 32, k::kKvSsdScaleBytes) == 0 &&
           std::memcmp(vvs.data(), ring.v_scale + (size_t) hb * 32, k::kKvSsdScaleBytes) == 0;
}

template <typename T>
static T* gpu_alloc_zero(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T) + 256) != cudaSuccess ||
        cudaMemset(p, 0, n * sizeof(T) + 256) != cudaSuccess) {
        std::fprintf(stderr, "CUDA alloc failed\n");
        std::exit(2);
    }
    return p;
}

static int run_gpu_append_wrap(k::KvSsdLayout lay, const char* name) {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int64_t kRingBlocks = 8;
    constexpr int64_t kTotalBlocks = 12;
    constexpr int64_t kCells = kTotalBlocks * kPage;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, HD = H * D;
    const size_t half = lay.half_bytes;
    const bool fp4 = !lay.has_scales;

    std::vector<int32_t> id_table(kTotalBlocks);
    std::iota(id_table.begin(), id_table.end(), 0);
    int32_t* d_table = gpu_alloc_zero<int32_t>(kTotalBlocks);
    cudaMemcpy(d_table, id_table.data(), kTotalBlocks * sizeof(int32_t), cudaMemcpyHostToDevice);

    uint8_t *d_vk = gpu_alloc_zero<uint8_t>((size_t) kTotalBlocks * half),
            *d_vv = gpu_alloc_zero<uint8_t>((size_t) kTotalBlocks * half);
    uint16_t *d_vks = fp4 ? nullptr : gpu_alloc_zero<uint16_t>((size_t) kTotalBlocks * 32),
             *d_vvs = fp4 ? nullptr : gpu_alloc_zero<uint16_t>((size_t) kTotalBlocks * 32);

    k::KvHostPools ring_dev{};
    k::KvSsdHostRing ring_host{};
    void* ring_base = nullptr;
    if (!k::kv_ssd_ring_alloc(kRingBlocks, lay, ring_dev, ring_host, ring_base)) return 1;

    std::mt19937 rng(fp4 ? 73 : 37);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_k((size_t) kCells * HD), h_v((size_t) kCells * HD), h_knorm(D, 1.0f);
    std::vector<uint16_t> h_k_bf((size_t) kCells * HD), h_v_bf((size_t) kCells * HD);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = nd(rng);
        h_v[i] = nd(rng);
        // BF16 inputs keep exact bf16 representation so float and bf16 paths are well-defined.
        uint32_t kb = 0, vb = 0;
        std::memcpy(&kb, &h_k[i], 4);
        std::memcpy(&vb, &h_v[i], 4);
        h_k_bf[i] = (uint16_t) (kb >> 16);
        h_v_bf[i] = (uint16_t) (vb >> 16);
    }
    float* d_k = gpu_alloc_zero<float>(h_k.size());
    float* d_k_scratch = gpu_alloc_zero<float>(4 * (size_t) HD);
    float* d_v = gpu_alloc_zero<float>(h_v.size());
    float* d_knorm = gpu_alloc_zero<float>(D);
    uint16_t* d_k_bf = gpu_alloc_zero<uint16_t>(h_k_bf.size());
    uint16_t* d_v_bf = gpu_alloc_zero<uint16_t>(h_v_bf.size());
    int32_t* d_steps = gpu_alloc_zero<int32_t>(4 * (size_t) k::kStepCount);
    int32_t* d_posk = gpu_alloc_zero<int32_t>(4 * (size_t) H);
    cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_knorm, h_knorm.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k_bf, h_k_bf.data(), h_k_bf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_bf, h_v_bf.data(), h_v_bf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    const k::RopeScaling sc{};
    auto clear_pools = [&] {
        cudaMemset(d_vk, 0, (size_t) kTotalBlocks * half);
        cudaMemset(d_vv, 0, (size_t) kTotalBlocks * half);
        if (!fp4) {
            cudaMemset(d_vks, 0, (size_t) kTotalBlocks * k::kKvSsdScaleBytes);
            cudaMemset(d_vvs, 0, (size_t) kTotalBlocks * k::kKvSsdScaleBytes);
        }
        std::memset(ring_host.k, 0, (size_t) kRingBlocks * half);
        std::memset(ring_host.v, 0, (size_t) kRingBlocks * half);
        if (!fp4) {
            std::memset(ring_host.k_scale, 0, (size_t) kRingBlocks * k::kKvSsdScaleBytes);
            std::memset(ring_host.v_scale, 0, (size_t) kRingBlocks * k::kKvSsdScaleBytes);
        }
        cudaDeviceSynchronize();
    };

    // 1. Fused decode kernel (qsa_dec_kv_post, part=1) across windows of n=1 and n=4 through wrap + KvSsdTier flush.
    clear_pools();
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", kTotalBlocks, 16, 16, lay, &err)) {
        std::fprintf(stderr, "GPU wrap tier init failed: %s\n", err.c_str());
        return 1;
    }
    tier.attach_write_ring(ring_dev, ring_host.k, ring_host.v, ring_host.k_scale, ring_host.v_scale);
    bool fused_ok = true;
    const int win_sizes[] = {1, 3, 4};
    int64_t cur = 0, widx = 0;
    while (cur < kCells) {
        const int n = (int) std::min<int64_t>(win_sizes[widx % 3], kCells - cur);
        ++widx;
        std::vector<int32_t> h_steps((size_t) n * k::kStepCount, 0);
        std::vector<int32_t> h_pk((size_t) n * H);
        for (int t = 0; t < n; ++t) {
            h_steps[(size_t) t * k::kStepCount + k::kStepPos] = (int32_t) (cur + t);
            for (int h = 0; h < H; ++h) h_pk[(size_t) t * H + h] = (int32_t) (cur + t);
        }
        cudaMemcpy(d_k_scratch, d_k + cur * HD, (size_t) n * HD * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_posk, h_pk.data(), h_pk.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        k::QsaDecKvPost a{};
        a.kcur = d_k_scratch; a.vcur = d_v + cur * HD;
        a.pos_k = d_posk; a.k_norm = d_knorm; a.steps = d_steps;
        a.page_table = d_table; a.host = ring_dev; a.part = 1; a.eps = 1e-6f;
        if (fp4) {
            a.k_q4 = d_vk; a.v_q4 = d_vv; a.kv_fp4 = true;
        } else {
            a.k_q = reinterpret_cast<int8_t*>(d_vk); a.v_q = reinterpret_cast<int8_t*>(d_vv);
            a.k_scale = d_vks; a.v_scale = d_vvs;
        }
        k::qsa_dec_kv_post(a, n, s, sc, nullptr);
        cudaDeviceSynchronize();
        const int64_t prev_blk = cur / kPage;
        const int64_t next_blk = (cur + n) / kPage;
        for (int64_t b = prev_blk; b < next_blk; ++b) {
            fused_ok = fused_ok && ring_slot_matches_vram(ring_host, lay, b, d_vk, d_vv, d_vks, d_vvs);
            fused_ok = fused_ok && tier.flush_committed(b + 1, /*cache_in_ram=*/false, /*force=*/true);
        }
        cur += n;
    }
    std::vector<uint8_t> rk(kTotalBlocks * half), rv(kTotalBlocks * half);
    std::vector<uint8_t> vk_all(kTotalBlocks * half), vv_all(kTotalBlocks * half);
    std::vector<uint16_t> rks(kTotalBlocks * 32), rvs(kTotalBlocks * 32), vks_all(kTotalBlocks * 32), vvs_all(kTotalBlocks * 32);
    cudaMemcpy(vk_all.data(), d_vk, kTotalBlocks * half, cudaMemcpyDeviceToHost);
    cudaMemcpy(vv_all.data(), d_vv, kTotalBlocks * half, cudaMemcpyDeviceToHost);
    if (!fp4) {
        cudaMemcpy(vks_all.data(), d_vks, kTotalBlocks * k::kKvSsdScaleBytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(vvs_all.data(), d_vvs, kTotalBlocks * k::kKvSsdScaleBytes, cudaMemcpyDeviceToHost);
    }
    fused_ok = fused_ok &&
        tier.read_blocks_split_host(0, kTotalBlocks, rk.data(), rv.data(),
                                    fp4 ? nullptr : rks.data(), fp4 ? nullptr : rvs.data()) &&
        rk == vk_all && rv == vv_all && (fp4 || (rks == vks_all && rvs == vvs_all));
    tier.shutdown();

    // 2. Standalone decode kernel (kv_append_q8_step / kv_append_q4_step).
    clear_pools();
    bool step_ok = true;
    for (int64_t pos = 0; pos < kCells; ++pos) {
        std::vector<int32_t> h_steps(k::kStepCount, 0);
        h_steps[k::kStepPos] = (int32_t) pos;
        cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (fp4) {
            k::kv_append_q4_step(d_vk, d_vv, d_table, d_steps, d_k + pos * HD, d_v + pos * HD, s, nullptr, &ring_dev,
                                 /*fp4=*/true);
        } else {
            k::kv_append_q8_step(reinterpret_cast<int8_t*>(d_vk), reinterpret_cast<int8_t*>(d_vv), d_vks, d_vvs,
                                 d_table, d_steps, d_k + pos * HD, d_v + pos * HD, s, nullptr, &ring_dev);
        }
        if ((pos + 1) % kPage == 0) {
            cudaDeviceSynchronize();
            step_ok = step_ok && ring_slot_matches_vram(ring_host, lay, pos / kPage, d_vk, d_vv, d_vks, d_vvs);
        }
    }

    // 3. Prefill batch kernels across unaligned chunk split and wrap (float + bf16 inputs).
    auto check_batch_wrap = [&](bool use_bf16) {
        clear_pools();
        const auto run_chunk = [&](int64_t p0, int64_t T) {
            if (fp4) {
                if (use_bf16) {
                    k::kv_append_fp4_bf16(d_vk, d_vv, d_table, p0, T, d_k_bf + p0 * HD, d_v_bf + p0 * HD, s,
                                          nullptr, &ring_dev, nullptr);
                } else {
                    k::kv_append_q4(d_vk, d_vv, d_table, p0, T, d_k + p0 * HD, d_v + p0 * HD, s, nullptr,
                                    &ring_dev, nullptr, /*fp4=*/true);
                }
            } else if (use_bf16) {
                basalt::prefill::kv_append(d_k_bf + p0 * HD, d_v_bf + p0 * HD, T, p0, d_table, kPage, nullptr, nullptr,
                                           reinterpret_cast<int8_t*>(d_vk), reinterpret_cast<int8_t*>(d_vv),
                                           d_vks, d_vvs, nullptr, &ring_dev, nullptr);
            } else {
                basalt::prefill::kv_append(d_k + p0 * HD, d_v + p0 * HD, T, p0, d_table, kPage, nullptr, nullptr,
                                           reinterpret_cast<int8_t*>(d_vk), reinterpret_cast<int8_t*>(d_vv),
                                           d_vks, d_vvs, nullptr, &ring_dev, nullptr);
            }
        };
        // First chunk fills blocks 0..3 cleanly + partial block 4; second crosses block 8 wrap boundary.
        run_chunk(0, 19);
        cudaDeviceSynchronize();
        bool ok = true;
        for (int64_t b = 0; b < 4; ++b) ok = ok && ring_slot_matches_vram(ring_host, lay, b, d_vk, d_vv, d_vks, d_vvs);
        run_chunk(19, kCells - 19);
        cudaDeviceSynchronize();
        for (int64_t b = 4; b < kTotalBlocks; ++b)
            ok = ok && ring_slot_matches_vram(ring_host, lay, b, d_vk, d_vv, d_vks, d_vvs);
        return ok;
    };

    const bool batch_f32_ok = check_batch_wrap(false);
    const bool batch_bf16_ok = check_batch_wrap(true);

    k::kv_ssd_ring_free(ring_base);
    cudaFree(d_table); cudaFree(d_vk); cudaFree(d_vv);
    if (d_vks) cudaFree(d_vks);
    if (d_vvs) cudaFree(d_vvs);
    cudaFree(d_k); cudaFree(d_k_scratch); cudaFree(d_v); cudaFree(d_knorm);
    cudaFree(d_k_bf); cudaFree(d_v_bf); cudaFree(d_steps); cudaFree(d_posk);

    const bool ok = fused_ok && step_ok && batch_f32_ok && batch_bf16_ok;
    std::printf("%s gpu_ring_wrap: fused=%d step=%d prefill_f32=%d prefill_bf16=%d: %s\n",
                name, fused_ok, step_ok, batch_f32_ok, batch_bf16_ok, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("No CUDA device; skipping.\n");
        return 77;
    }
    return run(k::KvSsdLayout::int8(), "int8") | run(k::KvSsdLayout::fp4(), "nvfp4") |
           run_gpu_append_wrap(k::KvSsdLayout::int8(), "int8") |
           run_gpu_append_wrap(k::KvSsdLayout::fp4(), "nvfp4");
}
