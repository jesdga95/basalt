// An arena keeps reading at the layout it opened with after the global layout changes.  A synthetic expert file; needs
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
        path = fs::temp_directory_path() / ("basalt-arena-layout-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void run() {
    constexpr int64_t layers = 1, experts = 2;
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
    ArenaExpertSource arena;
    require(arena.open(files, layers, experts, 1, err), err);
    const uint8_t* second = arena.blob(0, 1);
    require(second && second[0] == 'b' && second[blob - 1] == 'b', "the arena read the wrong expert");

    expert_layout_none(layers);
    require(arena.blob(0, 1) == second && arena.resident_blob(0, 1) == second, "arena lost its opening layout");
    arena.close();
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) return 77;
    try {
        run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arena_opening_layout_test: %s\n", e.what());
        return 1;
    }
    std::printf("arena_opening_layout_test: PASS\n");
    return 0;
}
