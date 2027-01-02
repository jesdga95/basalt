// tests/platform/cublas_library_test.cpp - unit test for cublas_missing_line() without loading cuBLAS.
#include "basalt/platform/cublas_library.hpp"

#include <cublas_v2.h>

#include <cstdio>
#include <string>

int main() {
    basalt::platform::CublasLibrary lib;
    lib.file = "missing_cublas";
    lib.problem = "not found";
    const std::string major = std::to_string(CUBLAS_VER_MAJOR);
    const std::string msg = basalt::platform::cublas_missing_line(lib);

    auto require = [&](const std::string& needle) {
        if (msg.find(needle) == std::string::npos) {
            std::fprintf(stderr, "missing %s in: %s\n", needle.c_str(), msg.c_str());
            return false;
        }
        return true;
    };

    bool ok = require("cuBLAS " + major + " did not load (not found)");
#if defined(_WIN32)
#if defined(_M_ARM64) || defined(__aarch64__)
    const std::string sub = "bin\\arm64\\";
    const std::string redist = "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-arm64/";
#else
    const std::string sub = "bin\\x64\\";
    const std::string redist = "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/";
#endif
    ok = ok && require(redist);
    ok = ok && require(sub + "cublas64_" + major + ".dll and " + sub + "cublasLt64_" + major + ".dll");
    ok = ok && require("beside basalt.exe");
    ok = ok && require("PATH");
    ok = ok && require("https://developer.nvidia.com/cuda-downloads");
#else
    ok = ok && require("https://developer.nvidia.com/cuda-downloads");
    ok = ok && require("ldconfig");
    ok = ok && require("LD_LIBRARY_PATH");
#endif
    if (!ok) return 1;
    std::puts("platform_cublas_library_test: ok");
    return 0;
}
