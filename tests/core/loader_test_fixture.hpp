// tests/core/loader_test_fixture.hpp - what the split loader_test translation units share.
#pragma once

#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#else
#include <process.h>
#endif

namespace loader_test {

inline int fails = 0;
inline void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

inline std::string test_file_path() {
#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = ::getpid();
#endif
    return (std::filesystem::current_path() / ("loader_test-" + std::to_string(pid) + ".bin")).string();
}

struct TestFile {
    std::string path;
    std::vector<uint8_t> bytes;
    explicit TestFile(uint64_t n) : path(test_file_path()), bytes(n) {
        std::mt19937_64 rng(7);
        for (uint8_t& b : bytes) b = (uint8_t) rng();
        std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
        check(f != nullptr, "open test file");
        if (f != nullptr) {
            check(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size(), "write test file");
            std::fclose(f);
        }
    }
    ~TestFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

inline bool has_device() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void device(const TestFile& f);
void cards_first(const TestFile& f);
void pinned_fallback(const TestFile& f);
}  // namespace loader_test
