// expert_cache_refill_test - ExpertCache::refill_queued puts every expert's own bytes in its slot, over more than one
// batch: with the file's pages out of memory, with half of them in, and with all of them; an expert without a blob fails
// the refill.  Exit 77 without a CUDA device or with too little free VRAM.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(BASALT_TEST_REFILL_FAILURE)
#include "basalt/platform/clock.hpp"

#include <atomic>
#include <cstring>
#include <thread>

namespace {
struct RefillFault {
    bool fail_wait;
    int copies = 0;
    int stream_waits = 0;
    int device_waits = 0;
};

RefillFault* active_fault = nullptr;
std::atomic<bool> release_copy{true};

void CUDART_CB hold_copy(void*) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!release_copy.load() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}
}  // namespace

extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __real_cudaDeviceSynchronize();

extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t size, cudaMemcpyKind kind, cudaStream_t stream) {
    if (active_fault != nullptr && kind == cudaMemcpyHostToDevice) {
        const int copy = ++active_fault->copies;
        if (copy == 1) {
            const auto code = cudaLaunchHostFunc(stream, hold_copy, nullptr);
            if (code != cudaSuccess) return code;
        }
        if (copy == 2) return cudaErrorMemoryAllocation;
    }
    return __real_cudaMemcpyAsync(dst, src, size, kind, stream);
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    if (active_fault != nullptr) {
        const int wait = ++active_fault->stream_waits;
        if (active_fault->fail_wait && wait == 1) return cudaErrorInvalidValue;
        release_copy.store(true);
    }
    return __real_cudaStreamSynchronize(stream);
}

extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    if (active_fault != nullptr) {
        ++active_fault->device_waits;
        release_copy.store(true);
    }
    return __real_cudaDeviceSynchronize();
}
#endif

namespace {
namespace cpu = basalt::kernels::cpu;
constexpr int kNvfp4 = 40;
constexpr int32_t kBlobs = 200;

class FileSource final : public basalt::core::ExpertSource {
public:
    FileSource(const uint8_t* base, uint64_t bytes) : base_(base), bytes_(bytes) {}
    const uint8_t* blob(int64_t, int64_t expert) override { return expert < kBlobs ? base_ + (uint64_t) expert * bytes_ : nullptr; }

private:
    const uint8_t* base_;
    uint64_t bytes_;
};

std::vector<uint8_t> pattern(int32_t expert, uint64_t bytes) {
    std::vector<uint8_t> b((size_t) bytes);
    uint32_t x = 2463534242u + (uint32_t) expert * 7919u;
    for (uint8_t& v : b) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        v = (uint8_t) x;
    }
    return b;
}

int fail(const std::string& what) {
    std::fprintf(stderr, "expert cache refill: %s\n", what.c_str());
    return 1;
}

#if defined(BASALT_TEST_REFILL_FAILURE)
int partial_refill(basalt::core::ExpertCache& cache, size_t bytes) {
    struct Resources {
        uint8_t* source = nullptr;
        cudaStream_t reuse = nullptr;
        ~Resources() {
            if (reuse != nullptr) cudaStreamDestroy(reuse);
            if (source != nullptr) cudaFreeHost(source);
        }
    } memory;
    if (cudaHostAlloc((void**) &memory.source, 2 * bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaStreamCreateWithFlags(&memory.reuse, cudaStreamNonBlocking) != cudaSuccess)
        return fail("could not allocate the partial-refill fixture");
    std::memset(memory.source, 0x52, 2 * bytes);
    FileSource src(memory.source, bytes);
    const std::vector<std::pair<int32_t, int32_t>> fills{{0, 0}, {1, 1}};
    const std::vector<uint8_t> reused(bytes, 0xa6);
    const std::string expected_error = std::string("ExpertCache::fill_slot_queued: ") + cudaGetErrorString(cudaErrorMemoryAllocation);
    for (bool fail_wait : {false, true}) {
        std::string err;
        RefillFault fault{fail_wait};
        release_copy.store(false);
        active_fault = &fault;
        const bool ok = cache.refill_queued(src, fills, err);
        active_fault = nullptr;
        const auto pending = cudaStreamQuery(nullptr);
        const auto write = cudaMemsetAsync(cache.device_slot(0), 0xa6, bytes, memory.reuse);
        const auto reused_done = cudaStreamSynchronize(memory.reuse);
        release_copy.store(true);
        const auto copy_done = cudaStreamSynchronize(nullptr);
        if (write != cudaSuccess || reused_done != cudaSuccess || copy_done != cudaSuccess)
            return fail("partial-refill fixture failed to settle");
        if (ok || fault.copies != 2 || err != expected_error)
            return fail("partial refill did not return the original copy error: " + err);
        if (!cache.verify_slot(0, reused.data(), err, (int64_t) bytes))
            return fail("a failed refill overwrote a reused slot: " + err);
        if (pending != cudaSuccess || fault.stream_waits != 1 || fault.device_waits != int(fail_wait))
            return fail("a failed refill returned without draining the accepted copy");
        std::printf("expert cache refill: a failed copy left reused bytes intact%s\n",
                    fail_wait ? " after the device wait" : "");
    }
    return 0;
}
#endif

int run(const std::string& path) {
    std::string err;
    cpu::NativeFmt f;
    if (!cpu::native_fmt(kNvfp4, kNvfp4, 2560, 640, f, err)) return fail(err);
    const uint64_t bytes = f.bytes;
    std::ostringstream layout;
    layout << "# experts v6: refill-test\n0 " << kNvfp4 << " " << kNvfp4 << " 0 " << bytes << "\n";
    if (!cpu::expert_layout_load_text(layout.str(), 1, 512, err, 2560, 640)) return fail(err);
    {
        std::FILE* out = basalt::platform::open_file_utf8(path, "wb");
        bool ok = out != nullptr;
        for (int32_t e = 0; e < kBlobs; ++e) {
            const auto b = pattern(e, bytes);
            ok = ok && std::fwrite(b.data(), 1, b.size(), out) == b.size();
        }
        if (out != nullptr) ok = std::fclose(out) == 0 && ok;
        if (!ok) return fail("the experts' file was not written");
    }
    auto view = basalt::platform::MappedFile::open_ro(path, &err);
    const int fd = basalt::platform::open_fd_utf8(path);
    if (!view || fd < 0) return fail("the experts' file does not open: " + err);
    struct Close { int fd; ~Close() { basalt::platform::close_fd(fd); } } close{fd};

    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess || free_bytes < kBlobs * bytes + (64u << 20)) {
        std::puts("too little free VRAM: skipped");
        return 77;
    }
    basalt::core::ExpertCache cache;
    if (!cache.open(kBlobs, 1, 512, (int64_t) bytes, err)) return fail(err);
    FileSource src(view->data(), bytes);
    std::vector<std::pair<int32_t, int32_t>> fills;
    for (int32_t e = 0; e < kBlobs; ++e) fills.emplace_back(e, kBlobs - 1 - e);
    const auto absent = [&] {
        int n = 0;
        for (int32_t e = 0; e < kBlobs; ++e) n += !basalt::platform::in_memory(view->data() + (uint64_t) e * bytes, bytes);
        return n;
    };
    const auto drop = [&](int32_t from) {
        basalt::platform::sync_fd(fd);
        view->release((uint64_t) from * bytes, (uint64_t) (kBlobs - from) * bytes);
        basalt::platform::advise_dontneed(fd, (uint64_t) from * bytes, (uint64_t) (kBlobs - from) * bytes);
    };
    const char* const passes[] = {"pages dropped", "half of them dropped", "all in memory"};
    for (int pass = 0; pass < 3; ++pass) {
        if (pass < 2) drop(pass == 0 ? 0 : kBlobs / 2);
        const int out = absent();
        if (cudaMemset(cache.device_slot(0), 0, (size_t) (kBlobs * bytes)) != cudaSuccess) return fail("clearing the slots");
        if (!cache.refill_queued(src, fills, err) || !cache.sync_queued(err)) return fail(err);
        for (const auto& [e, slot] : fills)
            if (!cache.verify_slot(slot, pattern(e, bytes).data(), err, (int64_t) bytes))
                return fail(std::string(passes[pass]) + ": " + err);
        std::printf("expert cache refill: %s: %d of %d blobs were out of memory, every slot holds its expert\n", passes[pass], out,
                    (int) kBlobs);
    }
    fills.emplace_back(kBlobs, 0);
    if (cache.refill_queued(src, fills, err)) return fail("an expert without a blob was accepted");
    if (!cache.sync_queued(err)) return fail(err);
#if defined(BASALT_TEST_REFILL_FAILURE)
    return partial_refill(cache, (size_t) bytes);
#else
    return 0;
#endif
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    const std::string path = basalt::platform::temp_dir() + "/basalt_expert_cache_refill_test_" +
                             std::to_string(basalt::platform::process_id()) + ".bin";
    const int code = run(path);
    basalt::platform::remove_file(path);
    return code;
}
