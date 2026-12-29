#include "basalt/core/staged_copy.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/progress.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using basalt::core::StagedCopy;

#if defined(BASALT_TEST_STAGED_FAILURE)
// Return errors without poisoning the CUDA context. Fail the sync on the stream whose record failed.
static thread_local int fail_record = 0, fail_sync = 0, sync_calls = 0;
static thread_local cudaStream_t failed_stream = nullptr;
extern "C" cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (fail_record > 0 && --fail_record == 0) {
        failed_stream = stream;
        return cudaErrorInvalidValue;
    }
    return __real_cudaEventRecord(event, stream);
}
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    ++sync_calls;
    if (fail_sync > 0 && (!failed_stream || stream == failed_stream)) {
        --fail_sync;
        return cudaErrorUnknown;
    }
    return __real_cudaStreamSynchronize(stream);
}
#endif

namespace {

int g_fail = 0;

#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) {                                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                      \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

void check_caller_device(int expected_caller) {
    if (expected_caller < 0) return;
    int cur = -1;
    const cudaError_t e = cudaGetDevice(&cur);
    CHECK(e == cudaSuccess && cur == expected_caller);
}

void check_init_rejected(StagedCopy& copy, int src_dev, int dst_dev, size_t piece_bytes, int expected_caller) {
    std::string err;
    if (expected_caller >= 0) (void) cudaGetLastError();
    const bool ok = copy.init(src_dev, dst_dev, piece_bytes, err);
    CHECK(!ok);
    CHECK(!copy.ready());
    CHECK(!err.empty());
    if (expected_caller >= 0) CHECK(cudaGetLastError() == cudaSuccess);
    check_caller_device(expected_caller);
}

void check_unready_calls_fail(StagedCopy& copy) {
    uint8_t src = 1;
    uint8_t dst = 0;
    std::string err;
    CHECK(!copy.ready());
    err.clear();
    CHECK(!copy.copy(&dst, &src, 1, err) && !err.empty());
    err.clear();
    CHECK(!copy.copy(&dst, &src, 0, err) && !err.empty());
    err.clear();
    CHECK(!copy.copy_rows(&dst, &src, 1, 1, 1, err) && !err.empty());
    err.clear();
    CHECK(!copy.copy_2d(&dst, 1, &src, 1, 1, 1, err) && !err.empty());
    err.clear();
    CHECK(!copy.wait(err) && !err.empty());
    bool ok = true;
    err.clear();
    copy.wait_and_update(ok, err);
    CHECK(!ok && !err.empty());
    err = "first error";
    copy.wait_and_update(ok, err);
    CHECK(!ok && err == "first error");
    (void) cudaGetLastError();
}

void check_transfer_works(StagedCopy& copy, int src_dev, int dst_dev, int caller) {
    constexpr size_t kPiece = 4096;
    constexpr size_t kBytes = kPiece * 5 + 137;
    constexpr size_t kRows = 7;
    constexpr size_t kWidth = 1024;
    constexpr size_t kSrcPitch = 1280;
    constexpr size_t kDstPitch = 1536;

    std::string err = "stale";
    (void) cudaGetLastError();
    CHECK(copy.init(src_dev, dst_dev, kPiece, err));
    CHECK(copy.ready());
    CHECK(cudaGetLastError() == cudaSuccess);
    check_caller_device(caller);
    if (!copy.ready()) return;

    std::vector<uint8_t> h_src(kBytes);
    for (size_t i = 0; i < kBytes; ++i)
        h_src[i] = (uint8_t) (((i * 37u) ^ (i >> 8) ^ (i >> 12) ^ 13u) & 0xffu);
    std::vector<uint8_t> h_got(kBytes, 0);

    CHECK(copy.copy(nullptr, nullptr, 0, err));
    CHECK(copy.copy_2d(nullptr, 16, nullptr, 16, 0, 4, err));
    CHECK(copy.copy_2d(nullptr, 16, nullptr, 16, 16, 0, err));
    CHECK(copy.wait(err));
    check_caller_device(caller);

    void* d_src = nullptr;
    void* d_dst = nullptr;
    CHECK(cudaSetDevice(src_dev) == cudaSuccess && cudaMalloc(&d_src, kBytes) == cudaSuccess);
    CHECK(cudaSetDevice(dst_dev) == cudaSuccess && cudaMalloc(&d_dst, kBytes) == cudaSuccess);
    CHECK(cudaSetDevice(caller) == cudaSuccess);
    if (d_src != nullptr && d_dst != nullptr) {
        CHECK(cudaSetDevice(src_dev) == cudaSuccess &&
              cudaMemcpy(d_src, h_src.data(), kBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaSetDevice(dst_dev) == cudaSuccess && cudaMemset(d_dst, 0xA5, kBytes) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaSetDevice(caller) == cudaSuccess);

        err.clear();
#if defined(BASALT_TEST_STAGED_FAILURE)
        // A single failed wait reports the original error, even if the cleanup drain succeeds.
        CHECK(copy.copy(d_dst, d_src, kBytes, err));
        sync_calls = 0;
        fail_sync = 1;
        CHECK(!copy.wait(err));
        CHECK(sync_calls == 2 && fail_sync == 0 && copy.ready());
        CHECK(err.find(basalt::core::cuda_error_text(cudaErrorUnknown)) != std::string::npos);
        check_caller_device(caller);

        // A failed stage must not skip the wait on a different stream.
        StagedCopy other;
        CHECK(other.init(src_dev, dst_dev, kPiece, err));
        CHECK(copy.copy(d_dst, d_src, kPiece, err));
        CHECK(other.copy(static_cast<uint8_t*>(d_dst) + kPiece, d_src, kPiece, err));
        bool ok = true;
        err.clear();
        sync_calls = 0;
        fail_sync = 1;
        copy.wait_and_update(ok, err);
        other.wait_and_update(ok, err);
        CHECK(!ok && sync_calls == 3 && fail_sync == 0);
        CHECK(err.find(basalt::core::cuda_error_text(cudaErrorUnknown)) != std::string::npos);
        CHECK(copy.ready() && other.ready());
        CHECK(!basalt::core::gpu_left_running().load());
        check_caller_device(caller);

        // An earlier queue error is still the one reported if waiting fails too.
        CHECK(other.copy(d_dst, d_src, kPiece, err));
        ok = false;
        err = "queue error";
        sync_calls = 0;
        fail_sync = 1;
        other.wait_and_update(ok, err);
        CHECK(!ok && sync_calls == 2 && fail_sync == 0 && err == "queue error");
        CHECK(other.ready());
        check_caller_device(caller);

        // Drop the first or second event after the copy on its stream was submitted. Even if the
        // first cleanup sync fails, finish both streams and report the original record error.
        for (bool pitched : {false, true}) {
            for (int event : {1, 2}) {
                err.clear();
                fail_record = event;
                fail_sync = 1;
                sync_calls = 0;
                const bool copied = pitched ? copy.copy_2d(d_dst, 64, d_src, 64, 32, 2, err)
                                            : copy.copy(d_dst, d_src, kPiece, err);
                CHECK(!copied && !fail_record && !fail_sync && sync_calls == 3);
                CHECK(err.find(basalt::core::cuda_error_text(cudaErrorInvalidValue)) != std::string::npos);
                CHECK(copy.ready() && !basalt::core::gpu_left_running().load());
                failed_stream = nullptr;
                check_caller_device(caller);
            }
        }
        err.clear();
#endif
        CHECK(copy.copy(d_dst, d_src, kBytes, err));
        CHECK(copy.wait(err));
        check_caller_device(caller);
        CHECK(cudaSetDevice(dst_dev) == cudaSuccess &&
              cudaMemcpy(h_got.data(), d_dst, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaSetDevice(caller) == cudaSuccess);
        CHECK(h_got == h_src);

        void* p_src = nullptr;
        void* p_dst = nullptr;
        CHECK(cudaHostAlloc(&p_src, kBytes, cudaHostAllocPortable) == cudaSuccess);
        CHECK(cudaHostAlloc(&p_dst, kBytes, cudaHostAllocPortable) == cudaSuccess);
        if (p_src != nullptr && p_dst != nullptr) {
            std::memcpy(p_src, h_src.data(), kBytes);
            std::memset(p_dst, 0, kBytes);
            CHECK(cudaSetDevice(dst_dev) == cudaSuccess && cudaMemset(d_dst, 0, kBytes) == cudaSuccess &&
                  cudaDeviceSynchronize() == cudaSuccess);
            CHECK(cudaSetDevice(caller) == cudaSuccess);

            err.clear();
            CHECK(copy.copy(d_dst, p_src, kBytes, err));
            CHECK(copy.wait(err));
            check_caller_device(caller);
            CHECK(cudaSetDevice(dst_dev) == cudaSuccess &&
                  cudaMemcpy(h_got.data(), d_dst, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaSetDevice(caller) == cudaSuccess);
            CHECK(h_got == h_src);

            err.clear();
            CHECK(copy.copy(p_dst, d_src, kBytes, err));
            CHECK(copy.wait(err));
            check_caller_device(caller);
            CHECK(std::memcmp(p_dst, h_src.data(), kBytes) == 0);
        }
        if (p_dst != nullptr) (void) cudaFreeHost(p_dst);
        if (p_src != nullptr) (void) cudaFreeHost(p_src);
    }
    if (d_dst != nullptr) {
        (void) cudaSetDevice(dst_dev);
        (void) cudaFree(d_dst);
    }
    if (d_src != nullptr) {
        (void) cudaSetDevice(src_dev);
        (void) cudaFree(d_src);
    }
    CHECK(cudaSetDevice(caller) == cudaSuccess);

    std::vector<uint8_t> h2_src(kRows * kSrcPitch, 0xCC);
    for (size_t r = 0; r < kRows; ++r)
        for (size_t c = 0; c < kWidth; ++c)
            h2_src[r * kSrcPitch + c] = (uint8_t) (((r + 1u) * 53u + c * 11u) & 0xffu);
    std::vector<uint8_t> h2_dst(kRows * kDstPitch, 0x55);

    void* d2_src = nullptr;
    void* d2_dst = nullptr;
    CHECK(cudaSetDevice(src_dev) == cudaSuccess && cudaMalloc(&d2_src, h2_src.size()) == cudaSuccess);
    CHECK(cudaSetDevice(dst_dev) == cudaSuccess && cudaMalloc(&d2_dst, h2_dst.size()) == cudaSuccess);
    CHECK(cudaSetDevice(caller) == cudaSuccess);
    if (d2_src != nullptr && d2_dst != nullptr) {
        CHECK(cudaSetDevice(src_dev) == cudaSuccess &&
              cudaMemcpy(d2_src, h2_src.data(), h2_src.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaSetDevice(dst_dev) == cudaSuccess &&
              cudaMemcpy(d2_dst, h2_dst.data(), h2_dst.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaSetDevice(caller) == cudaSuccess);

        err.clear();
        CHECK(copy.copy_2d(d2_dst, kDstPitch, d2_src, kSrcPitch, kWidth, kRows, err));
        CHECK(copy.wait(err));
        check_caller_device(caller);
        CHECK(cudaSetDevice(dst_dev) == cudaSuccess &&
              cudaMemcpy(h2_dst.data(), d2_dst, h2_dst.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaSetDevice(caller) == cudaSuccess);
        bool rows_ok = true;
        for (size_t r = 0; r < kRows && rows_ok; ++r) {
            if (std::memcmp(h2_dst.data() + r * kDstPitch, h2_src.data() + r * kSrcPitch, kWidth) != 0)
                rows_ok = false;
            for (size_t c = kWidth; c < kDstPitch && rows_ok; ++c)
                if (h2_dst[r * kDstPitch + c] != 0x55) rows_ok = false;
        }
        CHECK(rows_ok);

        void* d_packed = nullptr;
        CHECK(cudaSetDevice(dst_dev) == cudaSuccess && cudaMalloc(&d_packed, kRows * kWidth) == cudaSuccess &&
              cudaMemset(d_packed, 0, kRows * kWidth) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaSetDevice(caller) == cudaSuccess);
        if (d_packed != nullptr) {
            err.clear();
            CHECK(copy.copy_rows(d_packed, d2_src, kWidth, kRows, kSrcPitch, err));
            CHECK(copy.wait(err));
            check_caller_device(caller);
            std::vector<uint8_t> h_packed(kRows * kWidth, 0);
            CHECK(cudaSetDevice(dst_dev) == cudaSuccess &&
                  cudaMemcpy(h_packed.data(), d_packed, h_packed.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaSetDevice(caller) == cudaSuccess);
            bool packed_ok = true;
            for (size_t r = 0; r < kRows && packed_ok; ++r)
                if (std::memcmp(h_packed.data() + r * kWidth, h2_src.data() + r * kSrcPitch, kWidth) != 0)
                    packed_ok = false;
            CHECK(packed_ok);
            (void) cudaSetDevice(dst_dev);
            (void) cudaFree(d_packed);
            CHECK(cudaSetDevice(caller) == cudaSuccess);
        }

        void* p2_src = nullptr;
        void* p2_dst = nullptr;
        CHECK(cudaHostAlloc(&p2_src, h2_src.size(), cudaHostAllocPortable) == cudaSuccess);
        CHECK(cudaHostAlloc(&p2_dst, h2_dst.size(), cudaHostAllocPortable) == cudaSuccess);
        if (p2_src != nullptr && p2_dst != nullptr) {
            std::memcpy(p2_src, h2_src.data(), h2_src.size());
            std::memset(p2_dst, 0x33, h2_dst.size());
            CHECK(cudaSetDevice(dst_dev) == cudaSuccess && cudaMemset(d2_dst, 0x55, h2_dst.size()) == cudaSuccess &&
                  cudaDeviceSynchronize() == cudaSuccess);
            CHECK(cudaSetDevice(caller) == cudaSuccess);

            err.clear();
            CHECK(copy.copy_2d(d2_dst, kDstPitch, p2_src, kSrcPitch, kWidth, kRows, err));
            CHECK(copy.wait(err));
            check_caller_device(caller);
            CHECK(cudaSetDevice(dst_dev) == cudaSuccess &&
                  cudaMemcpy(h2_dst.data(), d2_dst, h2_dst.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaSetDevice(caller) == cudaSuccess);
            bool h2d_ok = true;
            for (size_t r = 0; r < kRows && h2d_ok; ++r) {
                if (std::memcmp(h2_dst.data() + r * kDstPitch, h2_src.data() + r * kSrcPitch, kWidth) != 0)
                    h2d_ok = false;
                for (size_t c = kWidth; c < kDstPitch && h2d_ok; ++c)
                    if (h2_dst[r * kDstPitch + c] != 0x55) h2d_ok = false;
            }
            CHECK(h2d_ok);

            err.clear();
            CHECK(copy.copy_2d(p2_dst, kDstPitch, d2_src, kSrcPitch, kWidth, kRows, err));
            CHECK(copy.wait(err));
            check_caller_device(caller);
            const auto* p2_bytes = static_cast<const uint8_t*>(p2_dst);
            bool d2h_ok = true;
            for (size_t r = 0; r < kRows && d2h_ok; ++r) {
                if (std::memcmp(p2_bytes + r * kDstPitch, h2_src.data() + r * kSrcPitch, kWidth) != 0)
                    d2h_ok = false;
                for (size_t c = kWidth; c < kDstPitch && d2h_ok; ++c)
                    if (p2_bytes[r * kDstPitch + c] != 0x33) d2h_ok = false;
            }
            CHECK(d2h_ok);
        }
        if (p2_dst != nullptr) (void) cudaFreeHost(p2_dst);
        if (p2_src != nullptr) (void) cudaFreeHost(p2_src);
    }
    if (d2_dst != nullptr) {
        (void) cudaSetDevice(dst_dev);
        (void) cudaFree(d2_dst);
    }
    if (d2_src != nullptr) {
        (void) cudaSetDevice(src_dev);
        (void) cudaFree(d2_src);
    }
    CHECK(cudaSetDevice(caller) == cudaSuccess);
    CHECK(cudaGetLastError() == cudaSuccess);
}

}  // namespace

int main(int argc, char** argv) {
    const bool run_gpu = argc > 1 && std::strcmp(argv[1], "--gpu") == 0;

    if (!run_gpu) {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 0) {
            (void) cudaGetLastError();
            n = 0;
        }
        int caller = -1;
        if (n > 0) {
            CHECK(cudaSetDevice(0) == cudaSuccess);
            caller = 0;
        }
        StagedCopy copy;
        check_unready_calls_fail(copy);
        check_init_rejected(copy, 0, 0, 0, caller);
        check_init_rejected(copy, -1, 0, 4096, caller);
        check_init_rejected(copy, 0, -1, 4096, caller);
        check_init_rejected(copy, -1, -1, 4096, caller);
        check_init_rejected(copy, n, 0, 4096, caller);
        check_init_rejected(copy, 0, n, 4096, caller);
        check_init_rejected(copy, n, n, 4096, caller);

        if (g_fail) {
            std::printf("staged_copy_test (cpu): %d failures\n", g_fail);
            return 1;
        }
        std::printf("staged_copy_test (cpu): OK\n");
        return 0;
    }

    int n = 0;
    const cudaError_t ce = cudaGetDeviceCount(&n);
    (void) cudaGetLastError();
    if (ce == cudaErrorNoDevice || (ce == cudaSuccess && n < 1)) {
        std::printf("staged_copy_test (gpu): SKIP (no CUDA device)\n");
        return 77;
    }
    if (ce != cudaSuccess) {
        std::printf("FAIL staged_copy_test (gpu): cudaGetDeviceCount failed: %s\n",
                    basalt::core::cuda_error_text(ce).c_str());
        return 1;
    }

    for (int caller = 0; caller < n; ++caller) {
        CHECK(cudaSetDevice(caller) == cudaSuccess);
        StagedCopy copy;
        check_init_rejected(copy, n, 0, 4096, caller);
        check_init_rejected(copy, 0, n, 4096, caller);
        check_init_rejected(copy, n, n, 4096, caller);
        check_init_rejected(copy, -1, 0, 4096, caller);
        check_init_rejected(copy, 0, -1, 4096, caller);
        check_init_rejected(copy, 0, 0, 0, caller);
        {
            std::string err;
            (void) cudaSetDevice(n);
            CHECK(!copy.init(0, n, 4096, err));
            CHECK(!copy.ready());
            CHECK(!err.empty());
            CHECK(cudaGetLastError() == cudaSuccess);
            check_caller_device(caller);
        }
        check_unready_calls_fail(copy);

        check_transfer_works(copy, 0, 0, caller);
        if (n >= 2) {
            check_transfer_works(copy, 0, 1, caller);
            check_transfer_works(copy, 1, 0, caller);
        }

        check_init_rejected(copy, 0, n, 4096, caller);
        check_init_rejected(copy, n, 0, 4096, caller);
        check_unready_calls_fail(copy);
        check_transfer_works(copy, 0, n > 1 ? 1 : 0, caller);
    }

    if (g_fail) {
        std::printf("staged_copy_test (gpu): %d failures\n", g_fail);
        return 1;
    }
    std::printf("staged_copy_test (gpu): OK (gpus=%d)\n", n);
    return 0;
}
