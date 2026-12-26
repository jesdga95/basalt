// src/models/mistral5/vision_full_card.cpp - the image encoder reads its largest picture on a card that has only the
// encode's region free (plus a small margin), as a start at a low --vram-reserve-mib leaves it once the copies are
// lent, and gives the rows of a read with memory to spare, also when it reads again.
// Usage: mistral5_vision_full_card <model.basalt>. Exits 77 (skip) without a GPU or a model path.
#include "basalt/platform/file.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

constexpr int kSkipCode = 77;
constexpr size_t kMiB = 1ull << 20;
// What the card keeps free beside the encode's region: enough for cudaMalloc to place the region, too little for a
// cuBLAS handle's default workspace pool.
constexpr size_t kMargin = 32 * kMiB;

// A fixed picture in the normalised range the preprocessing gives.
std::vector<float> planar_of(const ImagePlan& p) {
    std::vector<float> v((size_t) 3 * p.w() * p.h());
    uint32_t s = 12345u;
    for (float& x : v) {
        s = s * 1664525u + 1013904223u;
        x = (float) (s >> 8) / (float) (1u << 24) * 4.f - 2.f;
    }
    return v;
}

// Takes device memory until the card has between `keep` and `keep` plus two of the smallest blocks free.
bool fill_to(size_t keep, std::vector<void*>& taken, size_t& free_after) {
    size_t total = 0;
    if (cudaMemGetInfo(&free_after, &total) != cudaSuccess) return false;
    for (size_t block = 256 * kMiB; block >= kMiB; block /= 2)
        while (free_after >= keep + 2 * block) {
            void* p = nullptr;
            if (cudaMalloc(&p, block) != cudaSuccess) {
                (void) cudaGetLastError();
                break;
            }
            taken.push_back(p);
            if (cudaMemGetInfo(&free_after, &total) != cudaSuccess) return false;
        }
    return free_after >= keep;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("mistral5_vision_full_card: SKIP (no CUDA GPU)\n");
        return kSkipCode;
    }
    const std::string model_path = argc > 1 ? argv[1] : "";
    uint64_t msize = 0;
    if (model_path.empty() || !basalt::platform::file_size(model_path, msize)) {
        std::printf("mistral5_vision_full_card: SKIP (model not found at %s)\n", model_path.c_str());
        return kSkipCode;
    }
    Pack pack;
    std::string err;
    if (!open_pack(model_path, pack, err)) return std::printf("open: %s\n", err.c_str()), 1;
    if (!pack.geo.vision) {
        std::printf("mistral5_vision_full_card: SKIP (the pack has no image encoder)\n");
        return kSkipCode;
    }
    const int fd = basalt::platform::open_fd_utf8(model_path);
    ImageEncoder enc;
    if (!enc.stage(pack, fd, err)) return std::printf("stage: %s\n", err.c_str()), 1;

    // the largest picture, which takes the largest region
    const int side = pack.geo.v_image;
    const ImagePlan p = plan_image(side, side, side);
    const std::vector<float> planar = planar_of(p);
    const size_t region = ImageEncoder::region_bytes(pack.geo, p.cols, p.rows);

    // with memory to spare; this read also loads the encoder's kernels
    std::vector<float> roomy;
    if (!enc.run(planar, p, roomy, err)) return std::printf("read with memory to spare: %s\n", err.c_str()), 1;

    std::vector<void*> taken;
    size_t free_full = 0;
    const size_t keep = region + kMargin;
    if (!fill_to(keep, taken, free_full)) {
        for (void* t : taken) cudaFree(t);
        return std::printf("cannot fill the card to %zu MiB free\n", keep / kMiB), 1;
    }
    int fail = 0;
    for (int i = 0; i < 2; ++i) {
        std::vector<float> full;
        if (!enc.run(planar, p, full, err)) {
            std::printf("FAIL read %d on the full card (%zu MiB free, region %zu MiB): %s\n", i + 1, free_full / kMiB,
                        region / kMiB, err.c_str());
            ++fail;
            break;
        }
        if (full.size() != roomy.size() || std::memcmp(full.data(), roomy.data(), roomy.size() * sizeof(float)) != 0) {
            std::printf("FAIL read %d on the full card: its rows differ from the read with memory to spare\n", i + 1);
            ++fail;
        }
    }
    for (void* t : taken) cudaFree(t);
    if (fail) return 1;
    std::printf("mistral5_vision_full_card: %dx%d cells, %zu rows, region %zu MiB, %zu MiB free while read: 2 reads, "
                "rows bitwise equal to the read with memory to spare\n",
                p.cols, p.rows, roomy.size() / (size_t) pack.geo.n_embd, region / kMiB, free_full / kMiB);
    return 0;
}
