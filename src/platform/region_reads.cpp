// src/platform/region_reads.cpp - see include/basalt/platform/region_reads.hpp.
#include "basalt/platform/region_reads.hpp"

#if defined(_WIN32)
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/win.hpp"

#include <ioringapi.h>

namespace basalt::platform {
namespace {

// From the running system, so the engine still starts on a Windows without I/O rings.
struct Api {
    decltype(&::QueryIoRingCapabilities) capabilities = nullptr;
    decltype(&::CreateIoRing) create = nullptr;
    decltype(&::CloseIoRing) close = nullptr;
    decltype(&::SubmitIoRing) submit = nullptr;
    decltype(&::PopIoRingCompletion) pop = nullptr;
    decltype(&::BuildIoRingReadFile) read = nullptr;
    decltype(&::BuildIoRingRegisterFileHandles) files = nullptr;
    decltype(&::BuildIoRingRegisterBuffers) buffers = nullptr;
    bool ok = false;
};

const Api& api() {
    static const Api found = [] {
        Api a;
        const HMODULE m = GetModuleHandleW(L"kernelbase.dll");
        const auto get = [&](auto& f, const char* name) {
            f = m ? reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(m, name)) : nullptr;
            return f != nullptr;
        };
        a.ok = get(a.capabilities, "QueryIoRingCapabilities") && get(a.create, "CreateIoRing") && get(a.close, "CloseIoRing") &&
               get(a.submit, "SubmitIoRing") && get(a.pop, "PopIoRingCompletion") && get(a.read, "BuildIoRingReadFile") &&
               get(a.files, "BuildIoRingRegisterFileHandles") && get(a.buffers, "BuildIoRingRegisterBuffers");
        return a;
    }();
    return found;
}

constexpr int kSpins = 2000;   // looks at the ring before a wait sleeps: a read takes a few hundred microseconds

}  // namespace

struct RegionReads::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HIORING ring = nullptr;
    uint32_t queued = 0, flying = 0;
};

RegionReads::~RegionReads() {
    if (!impl_) return;
    if (impl_->ring) {
        Done d;
        while (impl_->flying > 0 && take(&d, 1, true) > 0) {}   // the kernel writes the region until its reads end
        api().close(impl_->ring);
    }
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    delete impl_;
}

bool RegionReads::open(const std::string& path, void* region, uint32_t bytes, uint32_t depth, std::string& err) {
    if (impl_) { err = "I/O ring: open already"; return false; }
    if (!api().ok) { err = "this Windows has no I/O rings (Windows 11 has)"; return false; }
    impl_ = new Impl;
    const auto fail = [&](const char* what, HRESULT h) {
        err = std::string("I/O ring: ") + what + " (" + os_error_text((uint32_t) h) + ")";
        return false;
    };
    impl_->file = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) return fail("cannot open the file", (HRESULT) GetLastError());
    IORING_CAPABILITIES cap{};
    HRESULT h = api().capabilities(&cap);
    if (SUCCEEDED(h)) h = api().create(cap.MaxVersion, IORING_CREATE_FLAGS{}, depth, 2 * depth, &impl_->ring);
    if (FAILED(h)) { impl_->ring = nullptr; return fail("cannot make one", h); }
    const IORING_BUFFER_INFO whole{region, bytes};
    h = api().files(impl_->ring, 1, &impl_->file, 0);
    if (SUCCEEDED(h)) h = api().buffers(impl_->ring, 1, &whole, 0);
    UINT32 n = 0;
    if (SUCCEEDED(h)) h = api().submit(impl_->ring, 2, INFINITE, &n);
    if (FAILED(h)) return fail("cannot register the region", h);
    IORING_CQE c;
    while (api().pop(impl_->ring, &c) == S_OK)
        if (FAILED(c.ResultCode)) return fail("cannot register the region", c.ResultCode);
    return true;
}

bool RegionReads::add(uint64_t off, uint32_t at, uint32_t bytes, uint64_t tag) {
    if (FAILED(api().read(impl_->ring, IoRingHandleRefFromIndex(0), IoRingBufferRefFromIndexAndOffset(0, at), bytes, off, (UINT_PTR) tag,
                          IOSQE_FLAGS_NONE)))
        return false;
    ++impl_->queued;
    return true;
}

bool RegionReads::start() {
    if (impl_->queued == 0) return true;
    UINT32 n = 0;
    if (FAILED(api().submit(impl_->ring, 0, 0, &n))) return false;
    impl_->flying += impl_->queued;
    impl_->queued = 0;
    return true;
}

int RegionReads::take(Done* out, int most, bool block) {
    int n = 0;
    for (int spin = 0; n < most && impl_->flying > 0;) {
        IORING_CQE c;
        const HRESULT h = api().pop(impl_->ring, &c);
        if (FAILED(h)) return -1;
        if (h == S_OK) {
            out[n++] = {c.UserData, SUCCEEDED(c.ResultCode) ? (uint32_t) c.Information : 0u};
            --impl_->flying;
        } else if (n > 0 || !block) {
            break;
        } else if (++spin < kSpins) {
            cpu_relax();
        } else if (UINT32 sent = 0; FAILED(api().submit(impl_->ring, 1, INFINITE, &sent))) {
            return -1;
        }
    }
    return n;
}

}  // namespace basalt::platform

#else

namespace basalt::platform {
struct RegionReads::Impl {};
RegionReads::~RegionReads() = default;
bool RegionReads::open(const std::string&, void*, uint32_t, uint32_t, std::string& err) { err = "not in this build"; return false; }
bool RegionReads::add(uint64_t, uint32_t, uint32_t, uint64_t) { return false; }
bool RegionReads::start() { return false; }
int RegionReads::take(Done*, int, bool) { return -1; }
}  // namespace basalt::platform

#endif
