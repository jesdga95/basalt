// The read counters of both expert sources stay exact when several threads call blob().  A synthetic expert file; needs
// a CUDA device (exits 77 without one).
#include "basalt/core/expert_source.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;
using namespace basalt::kernels::cpu;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-source-reads-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void check_concurrent_reads(ExpertSource& source) {
    constexpr int calls = 100000;
    const int64_t before = source.reads();
    const auto touch = [&] { for (int i = 0; i < calls; ++i) (void) source.blob(0, 0); };
    std::thread worker(touch);
    touch();
    worker.join();
    require(source.reads() == before + 2 * calls, "lost concurrent blob reads");
}

void run() {
    constexpr int64_t layers = 1, experts = 1;
    TempDirectory dir;
    NativeFmt fmt;
    std::string err;
    require(native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, fmt, err), err);
    const uint64_t blob = (uint64_t) fmt.bytes;
    {
        std::ofstream out(dir.path / "experts.bin", std::ios::binary);
        for (int64_t e = 0; e < experts; ++e) {
            const std::vector<char> bytes((size_t) blob, (char) ('a' + e));
            out.write(bytes.data(), (std::streamsize) bytes.size());
        }
        require((bool) out, "could not write the synthetic experts");
    }
    const std::string layout = "0 " + std::to_string(GGML_TYPE_IQ3_XXS) + ' ' + std::to_string(GGML_TYPE_IQ4_NL) +
                               " 0 " + std::to_string(blob) + '\n';
    require(expert_layout_load_text(layout, layers, experts, err, 2560, 640), err);

    ExpertFiles files;
    files.experts = FileRange((dir.path / "experts.bin").string());
    FileExpertSource mapped;
    require(mapped.open(files.experts, layers, experts, err), err);
    check_concurrent_reads(mapped);
    mapped.close();

    ArenaExpertSource arena;
    require(arena.open(files, layers, experts, 1, err), err);
    check_concurrent_reads(arena);
    arena.close();
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) return 77;
    try {
        run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expert_source_reads_test: %s\n", e.what());
        return 1;
    }
    std::printf("expert_source_reads_test: PASS\n");
    return 0;
}
