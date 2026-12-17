// Native half of vision_parity.py. Output patches or projected rows with a synthetic [IMG_BREAK].
#include "models/nemochonk/vision.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/platform/file.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
using namespace basalt;
using namespace basalt::models::nemochonk;

template<typename T>
void write(const char* path, const std::vector<T>& data) {
    auto* f = platform::open_file_utf8(path, "wb");
    if (!f) throw std::runtime_error("opening output failed");
    const auto got = std::fwrite(data.data(), sizeof(T), data.size(), f);
    if (std::fclose(f) || got != data.size()) throw std::runtime_error("writing output failed");
}

void run(int argc, char** argv) {
    std::string err;
    std::vector<uint8_t> file;
    if (!core::read_range(core::FileRange(argv[1]), file, err)) throw std::runtime_error(err);
    if (argc == 3) {
        int nx, ny;
        std::vector<uint16_t> patches;
        if (!vision_patches(file.data(), file.size(), patches, nx, ny, err)) throw std::runtime_error(err);
        write(argv[2], patches);
        std::printf("patch grid %d x %d\n", nx, ny);
        return;
    }
    core::ModelFile pack;
    if (!pack.open(argv[3], err, true)) throw std::runtime_error(err);
    Vision vis;
    if (!vis.stage(pack.range("vision/mmproj"), err)) throw std::runtime_error(err);
    std::vector<uint16_t> host(13 * width, kernels::bf16_from_f32(17.f));
    uint16_t* embedding = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&embedding), host.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMemcpy(embedding, host.data(), host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("test embedding upload failed");
    int n = 0;
    std::vector<float> rows;
    model::ImageGrid grid;
    const auto result = vis.encode(file.data(), file.size(), embedding, rows, n, grid);
    cudaFree(embedding);
    if (!result.ok()) throw std::runtime_error(result.message);
    if (!n || rows.size() != size_t(n) * width) throw std::runtime_error("bad projector shape");
    write(argv[2], rows);
    std::printf("%d rows of %d\n", n, width);
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4) {
        std::printf("usage: nemochonk_vision_parity IMAGE OUTPUT [PACK]\n");
        return 2;
    }
    run(argc, argv);
    return 0;
} catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
}
