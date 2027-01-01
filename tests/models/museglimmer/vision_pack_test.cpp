// tests/models/museglimmer/vision_pack_test.cpp - the image encoder on a pack's tower, on non-square patterned pictures:
// the geometry's video pool (compression 4); a still picture and a two-frame group of the same bytes give the same rows; a
// group pooled 2 x 2 against the same group run unpooled and pooled on the host as vLLM pools (_pool_video_features: the
// bf16 ln_post rows averaged in float32, then the 2 x 2 shuffle), within two bf16 steps of the largest input and a row
// cosine of 0.9999 (tools/museglimmer_video_pool_check.py's bounds). Needs a pack (argument or BASALT_MUSEGLIMMER_PACK)
// and a GPU; exits 77 without either. The cases follow PierpaoloPernici's Muse Glimmer vision parity test.
#include "basalt/core/cuda_error.hpp"
#include "basalt/platform/file.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using basalt::models::museglimmer::Pack;
using basalt::models::museglimmer::TensorRef;
using basalt::models::museglimmer::open_pack;
using namespace basalt::models::museglimmer::vision;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// a picture of w x h with structure at every scale: gradients, a checker of 7-pixel squares and a diagonal band
Rgb pattern(int w, int h) {
    Rgb p;
    p.w = w;
    p.h = h;
    p.px.resize((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* c = &p.px[((size_t) y * w + x) * 3];
            c[0] = (uint8_t) (255 * x / std::max(w - 1, 1));
            c[1] = (uint8_t) ((((x / 7) + (y / 7)) & 1) ? 220 : 35);
            c[2] = (uint8_t) (std::abs(x - 2 * y) % 64 < 12 ? 250 : 255 * y / std::max(h - 1, 1));
        }
    return p;
}

float bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&v, &u, 4);
    return v;
}

void group_case(ImageEncoder& enc, const Geometry& g, int w, int h) {
    const Rgb pic = pattern(w, h);
    const int gh = h / g.patch, gw = w / g.patch, W = g.width, p = g.video_pool;
    std::string err;
    std::vector<float> still, pair, pre_rows, pooled_rows, pre, got;
    if (!enc.run(pic, nullptr, 1, still, err) || !enc.run(pic, &pic, 1, pair, err, &pre) ||
        !enc.run(pic, &pic, p, pooled_rows, err, &got)) {
        check(false, "encode " + std::to_string(w) + "x" + std::to_string(h) + ": " + err);
        return;
    }
    const std::string at = std::to_string(w) + "x" + std::to_string(h) + " (" + std::to_string(gh) + " x " + std::to_string(gw) +
                           " patches)";
    check(still == pair, at + ": the still picture and the two-frame group of the same bytes give the same rows");
    const size_t cells = (size_t) gh * gw / (4 * p * p);
    check(got.size() == cells * 4 * W && pooled_rows.size() == cells * (size_t) g.text_width,
          at + ": the group pools to " + std::to_string(cells) + " rows");
    if (got.size() != cells * 4 * W || pre.size() != (size_t) gh * gw * W) return;
    // unshuffle the unpooled rows ([gh/2 * gw/2][4W], value c of patch (2 bi + dy, 2 bj + dx) at c * 4 + dy * 2 + dx)
    auto patch_value = [&](int y, int x, int c) {
        return pre[((size_t) (y / 2) * (gw / 2) + x / 2) * 4 * W + (size_t) c * 4 + (y % 2) * 2 + x % 2];
    };
    const int pw = gw / p;
    double worst_steps = 0, worst_cos = 1;
    size_t equal = 0;
    for (int m = 0; m < (int) cells; ++m) {
        double dot = 0, n1 = 0, n2 = 0;
        for (int q = 0; q < 4; ++q) {
            const int pr = (m / (pw / 2)) * 2 + q / 2, pc = (m % (pw / 2)) * 2 + q % 2;
            for (int c = 0; c < W; ++c) {
                float sum = 0, big = 0;
                for (int dy = 0; dy < p; ++dy)
                    for (int dx = 0; dx < p; ++dx) {
                        const float v = patch_value(pr * p + dy, pc * p + dx, c);
                        sum += v;
                        big = std::max(big, std::fabs(v));
                    }
                const float want = bf16(sum / (float) (p * p)), have = got[(size_t) m * 4 * W + (size_t) c * 4 + q];
                const double step = std::ldexp(1.0, std::ilogb(std::max(big, 1e-30f)) - 7);
                worst_steps = std::max(worst_steps, std::isnan(have) ? 1e9 : std::fabs(have - want) / step);
                equal += have == want;
                dot += (double) have * want;
                n1 += (double) have * have;
                n2 += (double) want * want;
            }
        }
        worst_cos = std::min(worst_cos, dot / (std::sqrt(n1 * n2) + 1e-30));
    }
    char what[240];
    std::snprintf(what, sizeof what,
                  "%s: pooled %d x %d like vLLM: %.2f%% of values equal, max %.2f bf16 steps of the largest input, row cosine "
                  "min %.6f",
                  at.c_str(), p, p, 100.0 * (double) equal / (double) got.size(), worst_steps, worst_cos);
    check(worst_steps <= 2 && worst_cos >= 0.9999, what);
}

// pictures and frame pairs of several sizes in one pass of the tower: each one's rows are those it has alone
void batch_case(ImageEncoder& enc, const Geometry& g) {
    const Rgb pics[] = {pattern(28, 28), pattern(448, 700), pattern(1008, 56), pattern(924, 924), pattern(252, 644)};
    const int cell = g.video_cell();
    const Rgb pairs[] = {pattern(5 * cell, 3 * cell), pattern(4 * cell, 2 * cell), pattern(5 * cell, 3 * cell), pattern(4 * cell, 2 * cell)};
    std::string err;
    auto same = [&](const std::vector<ImageEncoder::Frame>& frames, int pool) {
        std::vector<std::vector<float>> rows;
        if (!enc.run_batch(frames, pool, rows, err) || rows.size() != frames.size()) return false;
        for (size_t i = 0; i < frames.size(); ++i) {
            std::vector<float> alone;
            if (!enc.run(*frames[i].a, frames[i].b, pool, alone, err) || alone != rows[i]) return false;
        }
        return true;
    };
    std::vector<ImageEncoder::Frame> stills;
    for (const Rgb& p : pics) stills.push_back({&p, nullptr});
    check(same(stills, 1), "five pictures of different sizes in one pass give the rows each has alone " + err);
    check(same({{&pairs[0], &pairs[2]}, {&pairs[1], &pairs[3]}}, g.video_pool), "two frame pairs in one pass likewise " + err);

    // A second encoder reuses the staged host image, including the adapter between globals and layers.
    ImageEncoder shared;
    int device = 0;
    std::vector<float> expected, actual;
    const bool ready = cudaGetDevice(&device) == cudaSuccess &&
                       shared.stage_shared(enc, device, err) == ImageEncoder::ResourceResult::Ready;
    const bool match = ready && enc.run(pics[1], nullptr, 1, expected, err) &&
                       shared.run(pics[1], nullptr, 1, actual, err) && !expected.empty() && actual == expected;
    check(match, "shared staging preserves adapter and layer offsets " + err);
}

void scratch_case(ImageEncoder& enc, const Geometry& g) {
    const Rgb small = pattern(224, 112);
    const Rgb frame = pattern(18 * g.video_cell(), 13 * g.video_cell());
    const size_t bytes = enc.region_bytes((frame.w / g.cell()) * (frame.h / g.cell()));
    std::vector<float> expected, actual;
    std::string err;
    const bool reference = enc.run(frame, &frame, g.video_pool, expected, err);
    enc.release();
    check(reference, "standalone video group " + err);
    if (!reference) return;

    uint8_t* ptr = nullptr;
    constexpr size_t guard = 256;
    if (cudaMalloc((void**) &ptr, bytes + guard) != cudaSuccess) {
        check(false, "allocate device scratch");
        return;
    }
    int requests = 0, returns = 0;
    basalt::vision::RegionLender lender{
        [&](uint64_t, std::string& e) {
            ++requests;
            e = "no extra room";
            return false;
        },
        [&] { ++returns; }};
    check(cudaMemset(ptr + bytes, 0xa5, guard) == cudaSuccess, "initialize scratch boundary");
    enc.set_lender(lender, {ptr, bytes});
    const bool reused = enc.run(small, nullptr, 1, actual, err) && enc.run(frame, &frame, g.video_pool, actual, err);
    check(reused && actual == expected && requests == 0, "grow in borrowed scratch, video rows unchanged " + err);
    enc.release();
    enc.release();
    uint8_t fence[guard] = {};
    check(returns == 1 && cudaMemcpy(fence, ptr + bytes, guard, cudaMemcpyDeviceToHost) == cudaSuccess &&
              std::all_of(fence, fence + guard, [](uint8_t b) { return b == 0xa5; }),
          "release returns scratch once without freeing it or crossing its boundary");
    enc.set_lender(lender, {ptr, bytes - 1});
    check(enc.run(small, nullptr, 1, actual, err) && !enc.run(frame, &frame, g.video_pool, actual, err) &&
              requests == 1 && err == "no extra room",
          "outgrowing the scratch still checks the lender's reserve");
    enc.release();
    err.clear();
    enc.set_lender(lender, {ptr, bytes});
    check(enc.run(frame, &frame, g.video_pool, actual, err) && actual == expected && requests == 1,
          "scratch is reusable after a refused resize");
    enc.release();
    enc.set_lender({}, {});
    check(returns == 3 && cudaFree(ptr) == cudaSuccess, "scratch remains caller-owned");
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void weights_fallback_cpu_case() {
    constexpr uint64_t kBytes = 64 * 1024 + 137;
    uint8_t* ptr = nullptr;
    bool pinned = true;
    std::string err;
    check(!alloc_staged_weights(ptr, pinned, 0, err, (int) cudaErrorMemoryAllocation) &&
              ptr == nullptr && !pinned && !err.empty(),
          "empty allocation fails cleanly");
    for (const int sim : {(int) cudaErrorMemoryAllocation, (int) cudaErrorOperatingSystem, (int) cudaErrorNotSupported}) {
        ptr = nullptr;
        pinned = true;
        err.clear();
        const bool ok = alloc_staged_weights(ptr, pinned, kBytes, err, sim);
        check(ok && ptr != nullptr && !pinned && ((uintptr_t) ptr % 4096) == 0,
              "pin refusal " + std::to_string(sim) + " falls back to 4 KiB-aligned pageable RAM");
        if (ok && ptr != nullptr) {
            ptr[0] = 0x5a;
            ptr[kBytes - 1] = 0xa5;
            check(ptr[0] == 0x5a && ptr[kBytes - 1] == 0xa5 &&
                      free_staged_weights(ptr, pinned) == (int) cudaSuccess && ptr == nullptr && !pinned,
                  "pageable buffer is writable and released for pin refusal " + std::to_string(sim));
        }
    }
    for (const int sim : {(int) cudaErrorInvalidValue, (int) cudaErrorNoDevice}) {
        ptr = nullptr;
        pinned = true;
        err.clear();
        const std::string want = basalt::core::cuda_error_text(static_cast<cudaError_t>(sim));
        check(!alloc_staged_weights(ptr, pinned, kBytes, err, sim) && ptr == nullptr && !pinned &&
                  err.find(want) != std::string::npos,
              "non-pin CUDA error " + std::to_string(sim) + " propagates diagnostic without fallback");
    }
    ptr = nullptr;
    pinned = true;
    check(free_staged_weights(ptr, pinned) == (int) cudaSuccess && ptr == nullptr && !pinned,
          "free_staged_weights ignores null pointer and clears pinned flag");
    ImageEncoder enc;
    enc.set_fail_pinned_weights(true);
    check(!enc.staged() && !enc.weights_pinned(), "unstaged encoder reports unpinned weights");
}

void pageable_fallback_case(ImageEncoder& enc, const Geometry& g, int fd, const TensorFind& find) {
    const Rgb still = pattern(224, 112), other = pattern(112, 224);
    const ImageEncoder::Frame frames[] = {{&still, nullptr}, {&other, nullptr}};
    std::vector<float> ref_still, ref_vid, got_still, got_vid, got_shared;
    std::vector<std::vector<float>> ref_batch, got_batch;
    std::string err;
    const bool ref_ok = enc.run(still, nullptr, 1, ref_still, err) && enc.run_batch(frames, 1, ref_batch, err) &&
                        enc.run(still, &still, g.video_pool, ref_vid, err);
    enc.release();
    check(ref_ok && !ref_still.empty() && !ref_vid.empty(), "reference encode before pageable fallback " + err);
    if (!ref_ok) return;
    std::printf("ok   baseline encoder weights staged in %s RAM\n", enc.weights_pinned() ? "page-locked" : "pageable");

    ImageEncoder pageable;
    pageable.set_fail_pinned_weights(true);
    if (!pageable.stage(g, fd, find, err)) {
        check(false, "stage pageable fallback encoder " + err);
        return;
    }
    check(!pageable.weights_pinned() && pageable.weights_bytes() == enc.weights_bytes() &&
              cudaGetLastError() == cudaSuccess,
          "simulated pin refusal stages pageable weights with matching size");
    const bool got_ok = pageable.run(still, nullptr, 1, got_still, err) &&
                        pageable.run_batch(frames, 1, got_batch, err) &&
                        pageable.run(still, &still, g.video_pool, got_vid, err);
    pageable.release();
    const bool batch_same = got_batch.size() == ref_batch.size() &&
                            std::equal(got_batch.begin(), got_batch.end(), ref_batch.begin(), same_bits);
    check(got_ok && same_bits(got_still, ref_still) && batch_same && same_bits(got_vid, ref_vid),
          "pageable fallback matches baseline bits across still, batch, and video " + err);

    ImageEncoder shared;
    int device = 0;
    err.clear();
    const bool shared_ok = cudaGetDevice(&device) == cudaSuccess &&
                           shared.stage_shared(pageable, device, err) == ImageEncoder::ResourceResult::Ready &&
                           !shared.weights_pinned() && shared.run(still, nullptr, 1, got_shared, err) &&
                           same_bits(got_shared, ref_still);
    shared.release();
    check(shared_ok, "shared staging of pageable weights preserves mode and still bits " + err);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--weights-cpu") == 0) {
        weights_fallback_cpu_case();
        std::printf("%s\n", failures ? "FAILED" : "all ok");
        return failures ? 1 : 0;
    }
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string path = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (path.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    Pack pack;
    std::string err;
    if (!open_pack(path, pack, err)) return std::fprintf(stderr, "open: %s\n", err.c_str()), 1;
    Geometry g;
    if (!read_geometry(*pack.file.meta().get("gguf_kv"), pack.geo.n_embd, pack.geo.rms_eps, g, err))
        return std::fprintf(stderr, "geometry: %s\n", err.c_str()), 1;
    check(g.video_pool == 2, "the pack's video compression ratio is 4 (a 2 x 2 pool)");
    check(g.grid == 32 && g.patch == 14 && g.merge == 2, "a 32 x 32 position table, 14-pixel patches merged 2 x 2");
    const int fd = basalt::platform::open_fd_utf8(path);
    ImageEncoder enc;
    const TensorFind find = [&](const std::string& n, int& type, uint64_t& off, uint64_t& bytes) {
        const TensorRef* t = pack.find(n);
        if (!t) return false;
        type = t->type;
        off = t->offset;
        bytes = t->bytes;
        return true;
    };
    if (!enc.stage(g, fd, find, err)) return std::fprintf(stderr, "stage: %s\n", err.c_str()), 1;
    group_case(enc, g, 224, 112);   // wider than tall
    group_case(enc, g, 112, 336);   // taller than wide
    batch_case(enc, g);
    enc.release();
    // The encoder on another card (--vision-gpu): same picture, the same rows bit for bit.
    if (devices > 1) {
        const Rgb pic = pattern(224, 112);
        std::vector<float> main_rows;
        {
            ImageEncoder e;
            if (!e.stage(g, fd, find, err)) return std::fprintf(stderr, "stage main: %s\n", err.c_str()), 1;
            if (!e.run(pic, nullptr, 1, main_rows, err)) return std::fprintf(stderr, "run main: %s\n", err.c_str()), 1;
            e.release();
        }
        if (cudaSetDevice(1) != cudaSuccess) {
            cudaGetLastError();
        } else {
            size_t free_b = 0, total_b = 0;
            const bool room = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (2ull << 30);
            cudaSetDevice(0);
            if (!room) {
                std::printf("skip: GPU 1 has less than 2 GiB free for the encoder's region\n");
            } else {
                auto encode_on = [&](int dev, std::vector<float>& rows, bool resident = false) -> bool {
                    ImageEncoder e;
                    if (!e.stage(g, fd, find, err, dev, resident)) return false;
                    if (resident != e.weights_on_device()) return false;
                    if (!e.run(pic, nullptr, 1, rows, err)) return false;
                    e.release();
                    return true;
                };
                auto compare = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b, double& cos_out) {
                    double max_d = 0, dot = 0, n1 = 0, n2 = 0;
                    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                        max_d = std::max(max_d, (double) std::fabs(a[i] - b[i]));
                        dot += (double) a[i] * b[i];
                        n1 += (double) a[i] * a[i];
                        n2 += (double) b[i] * b[i];
                    }
                    const double cos = n1 > 0 && n2 > 0 ? dot / (std::sqrt(n1 * n2)) : 0;
                    cos_out = cos;
                    std::printf("  %s: max diff %.6g, cosine %.9f\n", what, max_d, cos);
                    return a.size() == b.size() && cos > 0.95;
                };
                std::vector<float> main2, off_rows, off2, res_rows, res2;
                double cos = 0;
                bool ok = encode_on(0, main2) && encode_on(1, off_rows) && encode_on(1, off2) &&
                          encode_on(1, res_rows, true) && encode_on(1, res2, true);
                if (!ok) {
                    check(false, std::string("encoding on GPU 0/1: ") + err);
                } else {
                    const bool same0 = main_rows == main2, same1 = off_rows == off2, same_res = res_rows == res2;
                    check(same0, "the encoder on GPU 0 is deterministic across fresh instances");
                    check(same1, "the encoder on GPU 1 is deterministic across fresh instances");
                    const bool close = compare("encoder GPU 1 vs GPU 0", off_rows, main_rows, cos);
                    check(close, "the encoder staged on GPU 1 gives rows equivalent to the main card's (cosine > 0.95)");
                    check(same_res && res_rows == off_rows,
                          "the encoder with its weights resident in GPU 1 VRAM matches the host-staged GPU 1 rows bit for bit");
                }
            }
        }
    }
    scratch_case(enc, g);
    pageable_fallback_case(enc, g, fd, find);
    basalt::platform::close_fd(fd);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
