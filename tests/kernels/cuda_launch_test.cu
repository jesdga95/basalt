// tests/kernels/cuda_launch_test.cu - unit test for include/basalt/kernels/cuda_launch.hpp and ptx_async.cuh.
#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/ptx_async.cuh"
#include "basalt/kernels/q8_mma.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

namespace launch = basalt::kernels::cuda_launch;
namespace ptx = basalt::kernels::ptx;

namespace {

__global__ void probe_smem_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int n) {
    extern __shared__ __align__(16) uint32_t smem[];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid * 4 < n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        ptx::cp_async_ca_16(smem + tid * 4, in + tid * 4);
        ptx::cp_async_commit();
        ptx::cp_async_wait<0>();
#else
        for (int k = 0; k < 4; ++k) smem[tid * 4 + k] = in[tid * 4 + k];
#endif
    }
    __syncthreads();
    if (tid * 4 < n) {
        for (int k = 0; k < 4; ++k) out[tid * 4 + k] = smem[tid * 4 + k] + 1u;
    }
}

__global__ void probe_bulk_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ __align__(128) uint32_t smem[128];
    __shared__ __align__(8) uint64_t bar;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        ptx::mbarrier_init(&bar, 1u);
        ptx::mbarrier_arrive_expect_tx(&bar, sizeof(smem));
        ptx::bulk_g2s(smem, in, sizeof(smem), &bar);
    }
    __syncthreads();
    ptx::mbarrier_wait(&bar, 0u);
    if (tid < 128) out[tid] = smem[tid] ^ 0x5Au;
#else
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 128) out[tid] = in[tid] ^ 0x5Au;
#endif
}

int fail(const char* msg, cudaError_t e = cudaSuccess) {
    if (e != cudaSuccess) std::fprintf(stderr, "cuda_launch_test FAIL: %s (%s)\n", msg, cudaGetErrorString(e));
    else std::fprintf(stderr, "cuda_launch_test FAIL: %s\n", msg);
    return 1;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("cuda_launch_test SKIPPED: no CUDA device\n");
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) return fail("cudaSetDevice(0)");

    const int cur = launch::current_device();
    if (cur != 0) return fail("current_device() != 0");

    cudaStream_t stream = nullptr;
    cudaError_t e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return fail("cudaStreamCreateWithFlags", e);

    if (launch::stream_device(nullptr) != 0) return fail("stream_device(nullptr) != 0");
    if (launch::stream_device(stream) != 0) return fail("stream_device(stream) != 0");

    // Verify stream_device and device_attrs remain capture-safe under all capture modes.
    for (cudaStreamCaptureMode mode :
         {cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeRelaxed}) {
        e = cudaStreamBeginCapture(stream, mode);
        if (e != cudaSuccess) return fail("cudaStreamBeginCapture", e);
        const int sdev = launch::stream_device(stream);
        const launch::DeviceAttrs attrs = launch::device_attrs(stream);
        cudaGraph_t graph = nullptr;
        e = cudaStreamEndCapture(stream, &graph);
        if (e != cudaSuccess) return fail("cudaStreamEndCapture invalidated by stream_device/device_attrs", e);
        cudaGraphDestroy(graph);
        if (sdev != 0 || attrs.sms <= 0) return fail("capture-mode device_attrs invalid");
    }

    int expected_sms = 0, expected_integ = 0;
    cudaDeviceGetAttribute(&expected_sms, cudaDevAttrMultiProcessorCount, 0);
    cudaDeviceGetAttribute(&expected_integ, cudaDevAttrIntegrated, 0);
    const launch::DeviceAttrs a = launch::device_attrs(0);
    if (a.sms != expected_sms || a.integrated != (expected_integ != 0)) return fail("device_attrs mismatch");
    if (launch::device_sms(0) != expected_sms) return fail("device_sms mismatch");
    if (launch::is_compact_integrated(0, 64) != (a.integrated && a.sms <= 64))
        return fail("is_compact_integrated mismatch");

    // Multi-threaded ensure_dynamic_smem and persistent_blocks cache test.
    constexpr size_t kLargeSmem = 64 * 1024;
    std::atomic<int> bad{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; ++t) {
        ths.emplace_back([&] {
            if (cudaSetDevice(0) != cudaSuccess) { bad.fetch_add(1); return; }
            if (launch::ensure_dynamic_smem<probe_smem_kernel>(16 * 1024, 0) != cudaSuccess) bad.fetch_add(1);
            if (launch::ensure_dynamic_smem<probe_smem_kernel>(kLargeSmem, 0) != cudaSuccess) bad.fetch_add(1);
            cudaError_t pe = cudaSuccess;
            const int blk = launch::persistent_blocks<probe_smem_kernel, 128, kLargeSmem>(0, &pe);
            if (pe != cudaSuccess || blk < expected_sms) bad.fetch_add(1);
        });
    }
    for (auto& th : ths) th.join();
    if (bad.load() != 0) return fail("concurrent ensure_dynamic_smem / persistent_blocks failed");

    // Functional check of cp_async_ca_16 and bulk_g2s/mbarrier_wait helpers.
    constexpr int kN = 128;
    uint32_t h_in[kN], h_out1[kN] = {}, h_out2[kN] = {};
    for (int i = 0; i < kN; ++i) h_in[i] = static_cast<uint32_t>(i * 7 + 3);
    uint32_t *d_in = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
    if (cudaMalloc(&d_in, sizeof(h_in)) != cudaSuccess || cudaMalloc(&d_out1, sizeof(h_out1)) != cudaSuccess ||
        cudaMalloc(&d_out2, sizeof(h_out2)) != cudaSuccess)
        return fail("cudaMalloc");
    cudaMemcpyAsync(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice, stream);
    probe_smem_kernel<<<1, 128, kLargeSmem, stream>>>(d_in, d_out1, kN);
    probe_bulk_kernel<<<1, 128, 0, stream>>>(d_in, d_out2);
    cudaMemcpyAsync(h_out1, d_out1, sizeof(h_out1), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out2, d_out2, sizeof(h_out2), cudaMemcpyDeviceToHost, stream);
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return fail("cudaStreamSynchronize", e);
    for (int i = 0; i < kN; ++i) {
        if (h_out1[i] != h_in[i] + 1u) return fail("cp_async_ca_16 output mismatch");
        if (h_out2[i] != (h_in[i] ^ 0x5Au)) return fail("bulk_g2s / mbarrier_wait output mismatch");
    }

    cudaFree(d_in);
    cudaFree(d_out1);
    cudaFree(d_out2);

    // Exercise both migrated launch paths in q8_mma.cu (q8_sliced_kernel at T=1 and q8_a16_mma_kernel at T=64).
    {
        constexpr int K = 1024, R = 64, T_max = 64;
        std::vector<int8_t> h_codes((size_t) R * K);
        std::vector<__half> h_scales((size_t) R * (K / 32));
        std::vector<__nv_bfloat16> h_x((size_t) T_max * K);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < K; ++k) h_codes[(size_t) r * K + k] = static_cast<int8_t>(((r * 3 + k) % 7) - 3);
            for (int g = 0; g < K / 32; ++g) h_scales[(size_t) r * (K / 32) + g] = __float2half(0.25f);
        }
        for (int t = 0; t < T_max; ++t)
            for (int k = 0; k < K; ++k)
                h_x[(size_t) t * K + k] = __float2bfloat16(((t + k) % 5) * 0.5f - 1.0f);
        uint8_t *d_codes = nullptr, *d_scales = nullptr;
        uint16_t* d_x = nullptr;
        float* d_y = nullptr;
        if (cudaMalloc(&d_codes, h_codes.size()) != cudaSuccess ||
            cudaMalloc(&d_scales, h_scales.size() * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_y, (size_t) T_max * R * sizeof(float)) != cudaSuccess)
            return fail("q8mma cudaMalloc");
        cudaMemcpyAsync(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_scales, h_scales.data(), h_scales.size() * sizeof(__half), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream);
        basalt::kernels::q8mma::Seg seg{d_codes, d_scales, R, d_y, R};
        for (int T : {1, 64}) {
            const auto tbl = T == 1 ? basalt::kernels::q8mma::Table::Projection : basalt::kernels::q8mma::Table::SwiGLU;
            basalt::kernels::q8mma::run(tbl, &seg, 1, K, d_x, T, stream);
            std::vector<float> h_y((size_t) T * R);
            cudaMemcpyAsync(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
            e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) return fail("q8mma sync", e);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < R; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k)
                        ref += static_cast<double>(h_codes[(size_t) r * K + k]) * 0.25 *
                               static_cast<double>(__bfloat162float(h_x[(size_t) t * K + k]));
                    if (std::fabs(h_y[(size_t) t * R + r] - ref) > 1e-2) return fail("q8mma output mismatch");
                }
            }
        }
        cudaFree(d_codes);
        cudaFree(d_scales);
        cudaFree(d_x);
        cudaFree(d_y);
    }

    cudaStreamDestroy(stream);
    std::printf("cuda_launch_test: ok (dev=0 sms=%d integrated=%d, q8mma T=1/64 ok)\n", a.sms, (int) a.integrated);
    return 0;
}
