// src/platform/kv_ssd_store.cpp - 4 KiB-aligned NVMe backing store (Win11 IoRing + IOCP fallback / POSIX).
#include "basalt/platform/kv_ssd_store.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(__has_include)
#if __has_include(<ioringapi.h>)
#include <ioringapi.h>
#if defined(NTDDI_WIN10_NI) && (NTDDI_VERSION >= NTDDI_WIN10_NI)
#define BASALT_HAS_WIN_IORING 1
#endif
#endif
#endif
#ifndef BASALT_HAS_WIN_IORING
#define BASALT_HAS_WIN_IORING 0
#endif
#else
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace basalt::platform {

namespace {

constexpr uint64_t kAlign = 4096;
std::atomic<uint64_t> g_file_seq{1};

bool is_aligned_ptr(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & (kAlign - 1)) == 0;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), w.data(), n);
    return w;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

#if defined(_WIN32) && BASALT_HAS_WIN_IORING
// Dynamically resolved Win11 IoRing API from kernelbase.dll so binaries still load on older Windows
// and do not require linking OneCore.lib into every target.
struct IoRingApi {
    using FnCreate = HRESULT(WINAPI*)(IORING_VERSION, IORING_CREATE_FLAGS, UINT32, UINT32, HIORING*);
    using FnClose = HRESULT(WINAPI*)(HIORING);
    using FnBuildRead = HRESULT(WINAPI*)(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF, UINT32, UINT64, UINT_PTR, IORING_SQE_FLAGS);
    using FnRegisterFiles = HRESULT(WINAPI*)(HIORING, UINT32, HANDLE const*, UINT_PTR);
    using FnRegisterBuffers = HRESULT(WINAPI*)(HIORING, UINT32, IORING_BUFFER_INFO const*, UINT_PTR);
    using FnSubmit = HRESULT(WINAPI*)(HIORING, UINT32, UINT32, UINT32*);
    using FnPop = HRESULT(WINAPI*)(HIORING, IORING_CQE*);

    FnCreate create = nullptr;
    FnClose close = nullptr;
    FnBuildRead build_read = nullptr;
    FnRegisterFiles register_files = nullptr;
    FnRegisterBuffers register_buffers = nullptr;
    FnSubmit submit = nullptr;
    FnPop pop = nullptr;
    bool loaded = false;

    static const IoRingApi& get() {
        static IoRingApi api = []() {
            IoRingApi a;
            HMODULE mod = GetModuleHandleW(L"kernelbase.dll");
            if (mod) {
                a.create = reinterpret_cast<FnCreate>(GetProcAddress(mod, "CreateIoRing"));
                a.close = reinterpret_cast<FnClose>(GetProcAddress(mod, "CloseIoRing"));
                a.build_read = reinterpret_cast<FnBuildRead>(GetProcAddress(mod, "BuildIoRingReadFile"));
                a.register_files = reinterpret_cast<FnRegisterFiles>(GetProcAddress(mod, "BuildIoRingRegisterFileHandles"));
                a.register_buffers = reinterpret_cast<FnRegisterBuffers>(GetProcAddress(mod, "BuildIoRingRegisterBuffers"));
                a.submit = reinterpret_cast<FnSubmit>(GetProcAddress(mod, "SubmitIoRing"));
                a.pop = reinterpret_cast<FnPop>(GetProcAddress(mod, "PopIoRingCompletion"));
                a.loaded = a.create && a.close && a.build_read && a.submit && a.pop;
            }
            return a;
        }();
        return api;
    }
};
#endif
#endif

}  // namespace

struct KvSsdStore::Impl {
    std::mutex io_mu;
    std::unique_lock<std::mutex> inflight_lk;
#ifdef _WIN32
    HANDLE h_rw = INVALID_HANDLE_VALUE;    // overlapped read+write (bound to IOCP if no IoRing, else used for writes + IoRing)
    HANDLE h_iocp = nullptr;
#if BASALT_HAS_WIN_IORING
    HIORING ring = nullptr;
    UINT32 ring_depth = 512;
    bool file_registered = false;
    uint8_t* reg_buf_base = nullptr;
    size_t reg_buf_bytes = 0;
    void* saved_reg_buf_base = nullptr;
    size_t saved_reg_buf_bytes = 0;
    size_t inflight_count = 0;
    std::vector<uint32_t> inflight_lens;
#endif
    bool sync_fallback_ok = true;
    std::vector<OVERLAPPED> ovs;
    std::vector<OVERLAPPED_ENTRY> entries;
#else
    int fd = -1;
    bool sync_fallback_ok = true;
#endif

#if defined(_WIN32) && BASALT_HAS_WIN_IORING
    bool reset_ioring_locked() {
        const IoRingApi& api = IoRingApi::get();
        if (ring != nullptr) {
            api.close(ring);
            ring = nullptr;
        }
        file_registered = false;
        reg_buf_base = nullptr;
        reg_buf_bytes = 0;
        inflight_count = 0;
        inflight_lens.clear();

        if (api.loaded && h_rw != INVALID_HANDLE_VALUE) {
            IORING_CREATE_FLAGS cf{};
            cf.Required = IORING_CREATE_REQUIRED_FLAGS_NONE;
            cf.Advisory = IORING_CREATE_ADVISORY_FLAGS_NONE;
            HRESULT hr = api.create(IORING_VERSION_3, cf, ring_depth, ring_depth, &ring);
            if (FAILED(hr)) hr = api.create(IORING_VERSION_2, cf, ring_depth, ring_depth, &ring);
            if (FAILED(hr)) ring = nullptr;

            if (ring != nullptr && api.register_files != nullptr) {
                HANDLE handles[1] = {h_rw};
                if (SUCCEEDED(api.register_files(ring, 1, handles, 0))) {
                    UINT32 submitted = 0;
                    IORING_CQE cqe{};
                    if (SUCCEEDED(api.submit(ring, 1, INFINITE, &submitted)) &&
                        SUCCEEDED(api.pop(ring, &cqe)) && SUCCEEDED(cqe.ResultCode)) {
                        file_registered = true;
                    } else {
                        api.close(ring);
                        ring = nullptr;
                    }
                }
            }
            if (ring != nullptr && saved_reg_buf_base != nullptr && saved_reg_buf_bytes > 0 &&
                api.register_buffers != nullptr) {
                IORING_BUFFER_INFO info{};
                info.Address = saved_reg_buf_base;
                info.Length = static_cast<UINT32>(saved_reg_buf_bytes);
                if (SUCCEEDED(api.register_buffers(ring, 1, &info, 0))) {
                    UINT32 submitted = 0;
                    IORING_CQE cqe{};
                    if (SUCCEEDED(api.submit(ring, 1, INFINITE, &submitted)) &&
                        SUCCEEDED(api.pop(ring, &cqe)) && SUCCEEDED(cqe.ResultCode)) {
                        reg_buf_base = static_cast<uint8_t*>(saved_reg_buf_base);
                        reg_buf_bytes = saved_reg_buf_bytes;
                    } else {
                        api.close(ring);
                        ring = nullptr;
                        file_registered = false;
                    }
                }
            }
        }
        if (ring == nullptr && h_iocp == nullptr && h_rw != INVALID_HANDLE_VALUE) {
            h_iocp = CreateIoCompletionPort(h_rw, nullptr, 1, 1);
        }
        return ring != nullptr || h_iocp != nullptr;
    }
#endif

    bool read_blocks_batch_locked(uint64_t block_bytes, const ReadReq* reqs, size_t count) {
#ifdef _WIN32
#if BASALT_HAS_WIN_IORING
        if (ring != nullptr) {
            const IoRingApi& api = IoRingApi::get();
            const IORING_HANDLE_REF file_ref = file_registered
                ? IoRingHandleRefFromIndex(0)
                : IoRingHandleRefFromHandle(h_rw);
            size_t pos = 0;
            while (pos < count) {
                const size_t chunk = std::min<size_t>(count - pos, ring_depth);
                for (size_t i = 0; i < chunk; ++i) {
                    const ReadReq& r = reqs[pos + i];
                    const uint64_t off = r.block_id * block_bytes;
                    const uint32_t len = static_cast<uint32_t>(r.n_blocks * block_bytes);
                    const auto* dst_bytes = static_cast<const uint8_t*>(r.dst_aligned);
                    const bool in_reg = reg_buf_base != nullptr &&
                                        dst_bytes >= reg_buf_base &&
                                        static_cast<size_t>(dst_bytes - reg_buf_base) + len <= reg_buf_bytes;
                    const IORING_BUFFER_REF buf_ref = in_reg
                        ? IoRingBufferRefFromIndexAndOffset(0, static_cast<UINT32>(dst_bytes - reg_buf_base))
                        : IoRingBufferRefFromPointer(r.dst_aligned);
                    if (FAILED(api.build_read(ring, file_ref, buf_ref, len, off, pos + i, IOSQE_FLAGS_NONE))) {
                        reset_ioring_locked();
                        return false;
                    }
                }
                UINT32 submitted = 0;
                if (FAILED(api.submit(ring, static_cast<UINT32>(chunk), INFINITE, &submitted))) {
                    reset_ioring_locked();
                    return false;
                }
                bool ok = true;
                for (size_t i = 0; i < chunk; ++i) {
                    IORING_CQE cqe{};
                    if (FAILED(api.pop(ring, &cqe))) {
                        reset_ioring_locked();
                        return false;
                    }
                    if (FAILED(cqe.ResultCode) || cqe.UserData < pos || cqe.UserData >= pos + chunk ||
                        cqe.Information != reqs[cqe.UserData].n_blocks * block_bytes) {
                        ok = false;
                    }
                }
                if (!ok) {
                    reset_ioring_locked();
                    return false;
                }
                pos += chunk;
            }
            return true;
        }
#endif

        // IOCP fallback
        if (ovs.size() < count) ovs.resize(count);
        if (entries.size() < count) entries.resize(count);

        size_t submitted = 0;
        for (size_t i = 0; i < count; ++i) {
            const ReadReq& r = reqs[i];
            const uint64_t off = r.block_id * block_bytes;
            const DWORD len = static_cast<DWORD>(r.n_blocks * block_bytes);
            OVERLAPPED& ov = ovs[i];
            ZeroMemory(&ov, sizeof(OVERLAPPED));
            ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            const BOOL ok = ReadFile(h_rw, r.dst_aligned, len, nullptr, &ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                if (submitted > 0) {
                    CancelIoEx(h_rw, nullptr);
                    size_t drained = 0;
                    while (drained < submitted) {
                        ULONG removed = 0;
                        if (!GetQueuedCompletionStatusEx(h_iocp, entries.data(),
                                                         static_cast<ULONG>(submitted - drained), &removed, INFINITE, FALSE)) {
                            break;
                        }
                        drained += removed;
                    }
                }
                return false;
            }
            ++submitted;
        }

        bool ok = true;
        size_t done = 0;
        while (done < count) {
            ULONG removed = 0;
            if (!GetQueuedCompletionStatusEx(h_iocp, entries.data(),
                                             static_cast<ULONG>(count - done), &removed, INFINITE, FALSE)) {
                return false;
            }
            for (ULONG i = 0; i < removed; ++i) {
                const OVERLAPPED* ovp = entries[i].lpOverlapped;
                if (ovp == nullptr || ovp < ovs.data() || ovp >= ovs.data() + count) {
                    ok = false;
                    continue;
                }
                const size_t idx = static_cast<size_t>(ovp - ovs.data());
                const DWORD want = static_cast<DWORD>(reqs[idx].n_blocks * block_bytes);
                if ((entries[i].Internal != 0 && static_cast<LONG>(entries[i].Internal) < 0) ||
                    entries[i].dwNumberOfBytesTransferred != want) {
                    ok = false;
                }
            }
            done += removed;
        }
        return ok;
#else
        for (size_t i = 0; i < count; ++i) {
            const ReadReq& r = reqs[i];
            const uint64_t total = r.n_blocks * block_bytes;
            const uint64_t off = r.block_id * block_bytes;
            uint8_t* dst = static_cast<uint8_t*>(r.dst_aligned);
            uint64_t done = 0;
            while (done < total) {
                const ssize_t n = ::pread(fd, dst + done, (size_t) (total - done), (off_t) (off + done));
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    return false;
                }
                done += (uint64_t) n;
            }
        }
        return true;
#endif
    }
};

KvSsdStore::~KvSsdStore() {
    close();
}

bool KvSsdStore::is_open() const {
#ifdef _WIN32
    return impl_ != nullptr && impl_->h_rw != INVALID_HANDLE_VALUE;
#else
    return impl_ != nullptr && impl_->fd >= 0;
#endif
}

bool KvSsdStore::using_ioring() const {
#if defined(_WIN32) && BASALT_HAS_WIN_IORING
    return impl_ != nullptr && impl_->ring != nullptr;
#else
    return false;
#endif
}

bool KvSsdStore::ioring_registered() const {
#if defined(_WIN32) && BASALT_HAS_WIN_IORING
    return impl_ != nullptr && impl_->ring != nullptr && impl_->file_registered && impl_->reg_buf_base != nullptr;
#else
    return false;
#endif
}

const char* KvSsdStore::backend_name() const {
#ifdef _WIN32
#if BASALT_HAS_WIN_IORING
    return impl_ != nullptr && impl_->ring != nullptr ? "IoRing" : "IOCP";
#else
    return "IOCP";
#endif
#else
    return "POSIX pread";
#endif
}

bool KvSsdStore::register_read_buffer(void* base_aligned, size_t bytes) {
    if (!is_open()) return false;
#if defined(_WIN32) && BASALT_HAS_WIN_IORING
    std::lock_guard<std::mutex> lk(impl_->io_mu);
    impl_->saved_reg_buf_base = base_aligned;
    impl_->saved_reg_buf_bytes = bytes;
    if (impl_->ring == nullptr) return true;
    const IoRingApi& api = IoRingApi::get();
    if (!api.register_buffers) return false;

    if (base_aligned == nullptr || bytes == 0) {
        if (impl_->reg_buf_base == nullptr) return true;
        impl_->reg_buf_base = nullptr;
        impl_->reg_buf_bytes = 0;
        if (SUCCEEDED(api.register_buffers(impl_->ring, 0, nullptr, 0))) {
            UINT32 submitted = 0;
            if (SUCCEEDED(api.submit(impl_->ring, 1, INFINITE, &submitted))) {
                IORING_CQE cqe{};
                api.pop(impl_->ring, &cqe);
            }
        }
        return true;
    }

    if (!is_aligned_ptr(base_aligned) || bytes > UINT32_MAX) return false;

    IORING_BUFFER_INFO info{};
    info.Address = base_aligned;
    info.Length = static_cast<UINT32>(bytes);
    if (FAILED(api.register_buffers(impl_->ring, 1, &info, 0))) {
        impl_->reg_buf_base = nullptr;
        impl_->reg_buf_bytes = 0;
        return false;
    }
    UINT32 submitted = 0;
    if (FAILED(api.submit(impl_->ring, 1, INFINITE, &submitted))) {
        impl_->reset_ioring_locked();
        return false;
    }
    IORING_CQE cqe{};
    if (FAILED(api.pop(impl_->ring, &cqe)) || FAILED(cqe.ResultCode)) {
        impl_->reset_ioring_locked();
        return false;
    }
    impl_->reg_buf_base = static_cast<uint8_t*>(base_aligned);
    impl_->reg_buf_bytes = bytes;
    return true;
#else
    (void) base_aligned;
    (void) bytes;
    return true;
#endif
}

bool KvSsdStore::open(const std::string& dir, uint64_t block_bytes, uint64_t max_blocks, std::string* err) {
    close();
    if (block_bytes == 0 || (block_bytes % kAlign) != 0 || max_blocks == 0) {
        if (err) *err = "kv_ssd_store: block_bytes must be a non-zero multiple of 4096 and max_blocks > 0";
        return false;
    }

    auto* im = new Impl();
#ifdef _WIN32
    std::wstring wdir;
    if (dir.empty()) {
        wchar_t tmp[MAX_PATH + 1]{};
        const DWORD n = GetTempPathW(MAX_PATH, tmp);
        if (n == 0 || n > MAX_PATH) {
            if (err) *err = "kv_ssd_store: GetTempPathW failed";
            delete im;
            return false;
        }
        wdir.assign(tmp, n);
    } else {
        wdir = utf8_to_wide(dir);
        if (!wdir.empty() && wdir.back() != L'\\' && wdir.back() != L'/') wdir.push_back(L'\\');
    }

    const uint64_t seq = g_file_seq.fetch_add(1, std::memory_order_relaxed);
    wchar_t name[128];
    swprintf(name, 128, L"basalt_kv_%lu_%llu.tmp", (unsigned long) GetCurrentProcessId(), (unsigned long long) seq);
    const std::wstring full = wdir + name;

    const DWORD flags = FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED |
                        FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_DELETE_ON_CLOSE;
    im->h_rw = CreateFileW(full.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, CREATE_ALWAYS, flags, nullptr);
    if (im->h_rw == INVALID_HANDLE_VALUE) {
        if (err) *err = "kv_ssd_store: CreateFileW failed (error " + std::to_string(GetLastError()) + ")";
        delete im;
        return false;
    }

#if BASALT_HAS_WIN_IORING
    // Try Win11 IoRing first (3-5x lower latency on small batches than IOCP).
    const IoRingApi& api = IoRingApi::get();
    if (api.loaded) {
        IORING_CREATE_FLAGS cf{};
        cf.Required = IORING_CREATE_REQUIRED_FLAGS_NONE;
        cf.Advisory = IORING_CREATE_ADVISORY_FLAGS_NONE;
        HRESULT hr = api.create(IORING_VERSION_3, cf, im->ring_depth, im->ring_depth, &im->ring);
        if (FAILED(hr)) hr = api.create(IORING_VERSION_2, cf, im->ring_depth, im->ring_depth, &im->ring);
        if (FAILED(hr)) im->ring = nullptr;

        // Pre-register the single backing file handle at index 0 so read SQEs avoid per-SQE handle lookup.
        if (im->ring != nullptr && api.register_files != nullptr) {
            HANDLE handles[1] = {im->h_rw};
            if (SUCCEEDED(api.register_files(im->ring, 1, handles, 0))) {
                UINT32 submitted = 0;
                IORING_CQE cqe{};
                if (SUCCEEDED(api.submit(im->ring, 1, INFINITE, &submitted)) &&
                    SUCCEEDED(api.pop(im->ring, &cqe)) && SUCCEEDED(cqe.ResultCode)) {
                    im->file_registered = true;
                }
            }
        }
    }

    if (im->ring == nullptr) {
#else
    {
#endif
        im->h_iocp = CreateIoCompletionPort(im->h_rw, nullptr, 1, 1);
        if (!im->h_iocp) {
            if (err) *err = "kv_ssd_store: CreateIoCompletionPort failed";
            CloseHandle(im->h_rw);
            delete im;
            return false;
        }
    }

    path_ = wide_to_utf8(full);
#else
    std::string base = dir;
    if (base.empty()) {
        const char* env_tmp = std::getenv("TMPDIR");
        base = (env_tmp != nullptr && env_tmp[0] != '\0') ? env_tmp : "/var/tmp";
    }
    if (!base.empty() && base.back() != '/') base.push_back('/');
    const uint64_t seq = g_file_seq.fetch_add(1, std::memory_order_relaxed);
    path_ = base + "basalt_kv_" + std::to_string((unsigned long) getpid()) + "_" + std::to_string((unsigned long long) seq) + ".tmp";
    int oflags = O_RDWR | O_CREAT | O_TRUNC;
#ifdef O_DIRECT
    im->fd = ::open(path_.c_str(), oflags | O_DIRECT, 0600);
    if (im->fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
        im->fd = ::open(path_.c_str(), oflags, 0600);
    }
#else
    im->fd = ::open(path_.c_str(), oflags, 0600);
#endif
    if (im->fd < 0) {
        if (err) *err = "kv_ssd_store: open failed (errno " + std::to_string(errno) + ")";
        delete im;
        return false;
    }
    ::unlink(path_.c_str());   // auto-delete on close or crash
#endif

    impl_ = im;
    block_bytes_ = block_bytes;
    max_blocks_ = max_blocks;
    return true;
}

void KvSsdStore::close() {
    if (!impl_) return;
    if (impl_->inflight_lk.owns_lock()) impl_->inflight_lk.unlock();
    {
        std::lock_guard<std::mutex> lk(impl_->io_mu);
#ifdef _WIN32
#if BASALT_HAS_WIN_IORING
        if (impl_->ring) {
            IoRingApi::get().close(impl_->ring);
            impl_->ring = nullptr;
        }
#endif
        if (impl_->h_iocp) {
            CloseHandle(impl_->h_iocp);
            impl_->h_iocp = nullptr;
        }
        if (impl_->h_rw != INVALID_HANDLE_VALUE) {
            CloseHandle(impl_->h_rw);
            impl_->h_rw = INVALID_HANDLE_VALUE;
        }
#else
        if (impl_->fd >= 0) {
            ::close(impl_->fd);
            impl_->fd = -1;
        }
#endif
    }
    delete impl_;
    impl_ = nullptr;
    block_bytes_ = 0;
    max_blocks_ = 0;
    path_.clear();
}

bool KvSsdStore::write_blocks(uint64_t first_block, const void* src_aligned, uint64_t n_blocks) {
    if (!is_open() || n_blocks == 0) return n_blocks == 0 && is_open();
    if (first_block + n_blocks > max_blocks_ || !is_aligned_ptr(src_aligned)) return false;

    const uint64_t total_bytes = n_blocks * block_bytes_;
    const uint64_t base_off = first_block * block_bytes_;
    const uint8_t* ptr = static_cast<const uint8_t*>(src_aligned);

#ifdef _WIN32
    // Chunk writes to <= 16 MiB per WriteFile to stay well within DWORD limits.
    constexpr uint64_t kMaxChunk = 16ULL * 1024ULL * 1024ULL;
    // Perf M2: one manual-reset event per THREAD, reused across calls. The old code created/closed a kernel
    // event per write_blocks call -- churn on the hot flush path (the worker drains and decode flushes call
    // this constantly). thread_local keeps it safe for concurrent users of one store from different threads;
    // ResetEvent before each chunk serializes reuse within a thread (write_blocks never re-enters itself).
    struct ThreadWriteEvent {
        HANDLE h = nullptr;
        ~ThreadWriteEvent() {
            if (h) CloseHandle(h);
        }
        HANDLE get() {
            if (!h) h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            return h;
        }
    };
    thread_local ThreadWriteEvent ev_guard;
    HANDLE ev = ev_guard.get();
    if (!ev) return false;

    uint64_t done = 0;
    while (done < total_bytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(kMaxChunk, total_bytes - done));
        const uint64_t off = base_off + done;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        // Low bit set prevents IOCP notification if h_rw is bound to an IOCP.
        ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | 1ULL);
        ResetEvent(ev);

        DWORD written = 0;
        BOOL ok = WriteFile(impl_->h_rw, ptr + done, chunk, &written, &ov);
        if (!ok) {
            const DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                return false;
            }
            if (!GetOverlappedResult(impl_->h_rw, &ov, &written, TRUE)) {
                return false;
            }
        }
        if (written != chunk) {
            return false;
        }
        done += chunk;
    }
    return true;
#else
    uint64_t done = 0;
    while (done < total_bytes) {
        const ssize_t w = ::pwrite(impl_->fd, ptr + done, (size_t) (total_bytes - done), (off_t) (base_off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        done += (uint64_t) w;
    }
    return true;
#endif
}

bool KvSsdStore::read_blocks_batch(const ReadReq* reqs, size_t count) {
    if (!is_open()) return false;
    if (count == 0) return true;

    for (size_t i = 0; i < count; ++i) {
        if (reqs[i].n_blocks == 0 || reqs[i].block_id + reqs[i].n_blocks > max_blocks_ ||
            !is_aligned_ptr(reqs[i].dst_aligned)) {
            return false;
        }
    }

    std::lock_guard<std::mutex> lk(impl_->io_mu);
    return impl_->read_blocks_batch_locked(block_bytes_, reqs, count);
}

bool KvSsdStore::submit_read_batch(const ReadReq* reqs, size_t count) {
    if (!is_open()) return false;
    std::unique_lock<std::mutex> lk(impl_->io_mu);
    if (count == 0) {
#if defined(_WIN32) && BASALT_HAS_WIN_IORING
        impl_->inflight_count = 0;
#endif
        impl_->sync_fallback_ok = true;
        return true;
    }

    for (size_t i = 0; i < count; ++i) {
        if (reqs[i].n_blocks == 0 || reqs[i].block_id + reqs[i].n_blocks > max_blocks_ ||
            !is_aligned_ptr(reqs[i].dst_aligned)) {
#if defined(_WIN32) && BASALT_HAS_WIN_IORING
            impl_->inflight_count = 0;
#endif
            impl_->sync_fallback_ok = false;
            return false;
        }
    }

#if defined(_WIN32) && BASALT_HAS_WIN_IORING
    if (impl_->ring != nullptr && count <= impl_->ring_depth) {
        const IoRingApi& api = IoRingApi::get();
        const IORING_HANDLE_REF file_ref = impl_->file_registered
            ? IoRingHandleRefFromIndex(0)
            : IoRingHandleRefFromHandle(impl_->h_rw);
        impl_->inflight_lens.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const ReadReq& r = reqs[i];
            const uint64_t off = r.block_id * block_bytes_;
            const uint32_t len = static_cast<uint32_t>(r.n_blocks * block_bytes_);
            impl_->inflight_lens[i] = len;
            const auto* dst_bytes = static_cast<const uint8_t*>(r.dst_aligned);
            const bool in_reg = impl_->reg_buf_base != nullptr &&
                                dst_bytes >= impl_->reg_buf_base &&
                                static_cast<size_t>(dst_bytes - impl_->reg_buf_base) + len <= impl_->reg_buf_bytes;
            const IORING_BUFFER_REF buf_ref = in_reg
                ? IoRingBufferRefFromIndexAndOffset(0, static_cast<UINT32>(dst_bytes - impl_->reg_buf_base))
                : IoRingBufferRefFromPointer(r.dst_aligned);
            if (FAILED(api.build_read(impl_->ring, file_ref, buf_ref, len, off, i, IOSQE_FLAGS_NONE))) {
                impl_->reset_ioring_locked();
                impl_->inflight_count = 0;
                impl_->sync_fallback_ok = false;
                return false;
            }
        }
        UINT32 submitted = 0;
        if (FAILED(api.submit(impl_->ring, /*waitOperations=*/0, 0, &submitted))) {
            impl_->reset_ioring_locked();
            impl_->inflight_count = 0;
            impl_->sync_fallback_ok = false;
            return false;
        }
        impl_->inflight_count = count;
        impl_->sync_fallback_ok = true;
        impl_->inflight_lk = std::move(lk);
        return true;
    }
    impl_->inflight_count = 0;
#endif
    impl_->sync_fallback_ok = impl_->read_blocks_batch_locked(block_bytes_, reqs, count);
    return impl_->sync_fallback_ok;
}

bool KvSsdStore::wait_read_batch() {
    if (!is_open()) return false;
    std::unique_lock<std::mutex> lk = impl_->inflight_lk.owns_lock()
        ? std::move(impl_->inflight_lk)
        : std::unique_lock<std::mutex>(impl_->io_mu);
#if defined(_WIN32) && BASALT_HAS_WIN_IORING
    if (impl_->ring != nullptr && impl_->inflight_count > 0) {
        const IoRingApi& api = IoRingApi::get();
        const size_t n = impl_->inflight_count;
        impl_->inflight_count = 0;
        UINT32 submitted = 0;
        if (FAILED(api.submit(impl_->ring, static_cast<UINT32>(n), INFINITE, &submitted))) {
            impl_->reset_ioring_locked();
            return false;
        }
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            IORING_CQE cqe{};
            if (FAILED(api.pop(impl_->ring, &cqe))) {
                impl_->inflight_lens.clear();
                impl_->reset_ioring_locked();
                return false;
            }
            if (FAILED(cqe.ResultCode) || cqe.UserData >= n ||
                cqe.Information != impl_->inflight_lens[cqe.UserData]) {
                ok = false;
            }
        }
        impl_->inflight_lens.clear();
        if (!ok) impl_->reset_ioring_locked();
        return ok;
    }
#endif
    return impl_->sync_fallback_ok;
}

}  // namespace basalt::platform
