// kv_disk_async_flush_test - GPU parity test for KvDiskBacking::begin_flush_from_stage / wait_async_flush
// against synchronous flush_from_stage across INT8 and FP16, back-to-back overlapped chunks, and multi-slice
// ranges exceeding staging_blocks. Exit 77 without a CUDA device.
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {
namespace k = basalt::kernels;

int fail(const char* msg, int line) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    return 1;
}

#define CHECK(cond) do { if (!(cond)) return fail(#cond, __LINE__); } while (0)

struct StageAlloc {
    int fmt = k::kKvInt8;
    size_t code_bytes = 0;
    size_t scale_elems = 0;
    void* k_buf = nullptr;
    void* v_buf = nullptr;
    uint16_t* ks_buf = nullptr;
    uint16_t* vs_buf = nullptr;
    int32_t* ident = nullptr;

    bool init(const k::QsaShapes& s, int64_t n_blocks, int kv_fmt) {
        fmt = kv_fmt;
        const size_t rows = (size_t) n_blocks * (size_t) s.n_head_kv * (size_t) s.page_size;
        const size_t elem = fmt == k::kKvF16 ? 2 : 1;
        code_bytes = rows * (size_t) s.head_dim * elem;
        scale_elems = fmt == k::kKvInt8 ? rows * (size_t) (s.head_dim / k::KV_Q8_GROUP) : 0;
        if (cudaMalloc(&k_buf, code_bytes) != cudaSuccess || cudaMalloc(&v_buf, code_bytes) != cudaSuccess ||
            cudaMalloc(&ident, (size_t) n_blocks * sizeof(int32_t)) != cudaSuccess)
            return false;
        if (scale_elems > 0 &&
            (cudaMalloc(&ks_buf, scale_elems * sizeof(uint16_t)) != cudaSuccess ||
             cudaMalloc(&vs_buf, scale_elems * sizeof(uint16_t)) != cudaSuccess))
            return false;
        std::vector<int32_t> id((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) id[(size_t) i] = (int32_t) i;
        return cudaMemcpy(ident, id.data(), id.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    k::QsaAttnPools pools() const {
        k::QsaAttnPools p{};
        p.page_table = ident;
        if (fmt == k::kKvInt8) {
            p.k_q = static_cast<int8_t*>(k_buf);
            p.v_q = static_cast<int8_t*>(v_buf);
            p.k_scale = ks_buf;
            p.v_scale = vs_buf;
        } else {
            p.k_pool = static_cast<uint16_t*>(k_buf);
            p.v_pool = static_cast<uint16_t*>(v_buf);
        }
        return p;
    }

    ~StageAlloc() {
        if (k_buf) cudaFree(k_buf);
        if (v_buf) cudaFree(v_buf);
        if (ks_buf) cudaFree(ks_buf);
        if (vs_buf) cudaFree(vs_buf);
        if (ident) cudaFree(ident);
    }
};

int run_format_case(int fmt, cudaStream_t cs, cudaStream_t copy_s, cudaEvent_t ev_ready, cudaEvent_t ev_pack,
                    const std::string& dir) {
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head_kv = 2;
    s.n_head = 16;
    constexpr int64_t kMaxBlocks = 96;
    constexpr int64_t kRingBlocks = 16;
    constexpr int64_t kStageBlocks = 24;  // small staging cap to exercise multi-slice (> 24) AND single-slice paths

    StageAlloc src, dst_sync, dst_async;
    CHECK(src.init(s, kMaxBlocks, fmt));
    CHECK(dst_sync.init(s, kMaxBlocks, fmt));
    CHECK(dst_async.init(s, kMaxBlocks, fmt));

    std::mt19937 rng(fmt == k::kKvInt8 ? 1337u : 4242u);
    std::vector<uint8_t> h_k(src.code_bytes), h_v(src.code_bytes);
    for (size_t i = 0; i < src.code_bytes; ++i) {
        h_k[i] = (uint8_t) (rng() & 0xFFu);
        h_v[i] = (uint8_t) (rng() & 0xFFu);
    }
    std::vector<uint16_t> h_ks(src.scale_elems), h_vs(src.scale_elems);
    for (size_t i = 0; i < src.scale_elems; ++i) {
        h_ks[i] = (uint16_t) (0x3800u | (rng() & 0x03FFu));
        h_vs[i] = (uint16_t) (0x3800u | (rng() & 0x03FFu));
    }
    CHECK(cudaMemcpy(src.k_buf, h_k.data(), src.code_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(src.v_buf, h_v.data(), src.code_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    if (src.scale_elems > 0) {
        CHECK(cudaMemcpy(src.ks_buf, h_ks.data(), src.scale_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
              cudaSuccess);
        CHECK(cudaMemcpy(src.vs_buf, h_vs.data(), src.scale_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
              cudaSuccess);
    }
    CHECK(cudaMemset(dst_sync.k_buf, 0, dst_sync.code_bytes) == cudaSuccess);
    CHECK(cudaMemset(dst_sync.v_buf, 0, dst_sync.code_bytes) == cudaSuccess);
    CHECK(cudaMemset(dst_async.k_buf, 0, dst_async.code_bytes) == cudaSuccess);
    CHECK(cudaMemset(dst_async.v_buf, 0, dst_async.code_bytes) == cudaSuccess);

    const size_t ring_bytes = (size_t) kRingBlocks * (size_t) s.n_head_kv * (size_t) s.page_size *
                              (size_t) s.head_dim * (fmt == k::kKvF16 ? 2 : 1);
    const size_t ring_scales = fmt == k::kKvInt8
                                   ? (size_t) kRingBlocks * (size_t) s.n_head_kv * (size_t) s.page_size *
                                         (size_t) (s.head_dim / k::KV_Q8_GROUP)
                                   : 0;
    std::vector<int8_t> rk(ring_bytes, 0), rv(ring_bytes, 0);
    std::vector<uint16_t> rks(ring_scales, 0), rvs(ring_scales, 0);

    std::string err;
    // Reference: synchronous flush_from_stage of all 96 blocks.
    k::KvDiskBacking ref_disk;
    CHECK(ref_disk.init(dir, 1, kMaxBlocks, s, err, kRingBlocks, kStageBlocks, fmt));
    CHECK(ref_disk.register_layer(0, rk.data(), rv.data(), ring_scales ? rks.data() : nullptr,
                                  ring_scales ? rvs.data() : nullptr, err));
    CHECK(ref_disk.flush_from_stage(0, src.pools(), 0, kMaxBlocks, cs, err));
    CHECK(ref_disk.stage_to_device(0, dst_sync.pools(), kMaxBlocks, cs, err, 0));

    // Candidate: back-to-back async flushes covering [0, 16), [16, 48) (> staging_blocks!), [48, 80), [80, 96).
    k::KvDiskBacking async_disk;
    CHECK(async_disk.init(dir, 1, kMaxBlocks, s, err, kRingBlocks, kStageBlocks, fmt));
    CHECK(async_disk.register_layer(0, rk.data(), rv.data(), ring_scales ? rks.data() : nullptr,
                                    ring_scales ? rvs.data() : nullptr, err));
    const int64_t spans[][2] = {{0, 16}, {16, 32}, {48, 32}, {80, 16}};
    for (const auto& sp : spans) {
        CHECK(async_disk.begin_flush_from_stage(0, src.pools(), sp[0], sp[1], cs, copy_s, ev_ready, ev_pack, err));
    }
    // stage_to_device must implicitly wait for the last in-flight async flush before reading back all 96 blocks.
    CHECK(async_disk.stage_to_device(0, dst_async.pools(), kMaxBlocks, cs, err, 0));
    CHECK(async_disk.flushed_blocks(0) == kMaxBlocks);
    CHECK(async_disk.counters().disk_writes == (uint64_t) kMaxBlocks);
    CHECK(async_disk.counters().bytes_written == ref_disk.counters().bytes_written);
    CHECK(cudaStreamSynchronize(cs) == cudaSuccess);

    std::vector<uint8_t> k_ref(src.code_bytes), v_ref(src.code_bytes), k_got(src.code_bytes), v_got(src.code_bytes);
    CHECK(cudaMemcpy(k_ref.data(), dst_sync.k_buf, src.code_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(v_ref.data(), dst_sync.v_buf, src.code_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(k_got.data(), dst_async.k_buf, src.code_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(v_got.data(), dst_async.v_buf, src.code_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(k_ref == h_k && v_ref == h_v);
    CHECK(k_got == k_ref && v_got == v_ref);

    if (src.scale_elems > 0) {
        std::vector<uint16_t> ks_ref(src.scale_elems), vs_ref(src.scale_elems), ks_got(src.scale_elems),
            vs_got(src.scale_elems);
        CHECK(cudaMemcpy(ks_ref.data(), dst_sync.ks_buf, src.scale_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        CHECK(cudaMemcpy(vs_ref.data(), dst_sync.vs_buf, src.scale_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        CHECK(cudaMemcpy(ks_got.data(), dst_async.ks_buf, src.scale_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        CHECK(cudaMemcpy(vs_got.data(), dst_async.vs_buf, src.scale_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        CHECK(ks_ref == h_ks && vs_ref == h_vs);
        CHECK(ks_got == ks_ref && vs_got == vs_ref);
    }

    // Releasing while an async flush is still in flight must drain cleanly without error or UB.
    CHECK(async_disk.begin_flush_from_stage(0, src.pools(), 0, 16, cs, copy_s, ev_ready, ev_pack, err));
    async_disk.release();
    ref_disk.release();
    return 0;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("kv_disk_async_flush_test: no CUDA device, skipping\n");
        return 77;
    }
    cudaStream_t cs = nullptr, copy_s = nullptr;
    cudaEvent_t ev_ready = nullptr, ev_pack = nullptr;
    CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&copy_s, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming) == cudaSuccess);
    CHECK(cudaEventCreateWithFlags(&ev_pack, cudaEventDisableTiming) == cudaSuccess);

    const auto tmp = std::filesystem::temp_directory_path() / "basalt_kv_disk_async_flush_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);

    const int r_i8 = run_format_case(k::kKvInt8, cs, copy_s, ev_ready, ev_pack, tmp.string());
    const int r_f16 = r_i8 == 0 ? run_format_case(k::kKvF16, cs, copy_s, ev_ready, ev_pack, tmp.string()) : r_i8;

    std::filesystem::remove_all(tmp, ec);
    cudaEventDestroy(ev_pack);
    cudaEventDestroy(ev_ready);
    cudaStreamDestroy(copy_s);
    cudaStreamDestroy(cs);

    if (r_f16 != 0) return 1;
    std::printf("kv_disk_async_flush_test: ok (int8 + fp16 bitwise identical)\n");
    return 0;
}
