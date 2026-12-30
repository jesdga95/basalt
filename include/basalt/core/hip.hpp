#pragma once

#include "basalt/core/buffer_arena.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace basalt::core {

struct HipDevice {
    std::string name, arch;
    uint32_t wave, shared_bytes, max_threads;
    int runtime;
    static HipDevice current();
    // Free and used bytes on the whole device, including other clients.
    static std::pair<uint64_t, uint64_t> memory();
};

class HipStorage {
public:
    struct Error : std::runtime_error {
        Error(const char* what, int code);
    };
    explicit HipStorage(uint64_t bytes);
    ~HipStorage();
    HipStorage(const HipStorage&) = delete;
    HipStorage& operator=(const HipStorage&) = delete;
    void* pointer(uint64_t offset) const;
    void upload(uint64_t offset, const void* src, uint64_t bytes);
    void download(uint64_t offset, void* dst, uint64_t bytes);
    void synchronize();

private:
    void* data_ = nullptr;
    uint64_t size_;
};
using HipArena = BufferArena<HipStorage>;

// Reusable page-locked scratch for small round trips on the default stream.
class HipTransfer {
public:
    explicit HipTransfer(size_t capacity);
    ~HipTransfer();
    HipTransfer(const HipTransfer&) = delete;
    HipTransfer& operator=(const HipTransfer&) = delete;
    void upload(void* device, const void* src, size_t bytes);
    void download(void* dst, const void* device, size_t bytes);

private:
    void* host_ = nullptr;
    size_t capacity_;
    bool pending_ = false;
};

// Compile one source module for the active GPU and reuse its entry points.
class HipModule {
public:
    explicit HipModule(const char* source);
    ~HipModule();
    HipModule(const HipModule&) = delete;
    HipModule& operator=(const HipModule&) = delete;
    void enqueue(const char* name, unsigned blocks, unsigned threads, void** arguments);
    void launch(const char* name, unsigned blocks, unsigned threads, void** arguments);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::core
