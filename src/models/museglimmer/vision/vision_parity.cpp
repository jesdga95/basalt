// src/models/museglimmer/vision/vision_parity.cpp - the image encoder's rows for pictures and frame clips, with the patch rows
// they came from, as .npy files for tools/museglimmer_vision_parity.py to hold against the float32 reference
// (tools/museglimmer_vision_reference.py):
//
//   museglimmer_vision_parity [--cpu] PACK OUT_DIR NAME=IMAGE ... NAME=FRAMES.npy ...
//
// A picture is read as the server reads it; FRAMES.npy is uint8 [frames][h][w][3], every frame kept, resized to the video
// plan and paired. Writes OUT_DIR/NAME.pixels.npy (the patch rows [patches][1176]) and, without --cpu, NAME.rows.npy and
// NAME.shuffled.npy (the adapter's input rows [cells][4 x width]); for frames also NAME.prepool.npy, the same groups run
// with no pooling (the shuffled rows of every patch), and NAME.grid.npy (gh, gw of a group's patches), for
// tools/museglimmer_video_pool_check.py.
#include "basalt/platform/file.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::museglimmer;
using namespace basalt::models::museglimmer::vision;

void save_npy(const std::string& path, const std::vector<float>& v, const std::vector<size_t>& shape) {
    std::string dims;
    for (size_t d : shape) dims += std::to_string(d) + ",";
    std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((h.size() + 11) % 64) h += ' ';
    h += '\n';
    std::ofstream o(path, std::ios::binary);
    o.write("\x93NUMPY\x01\x00", 8);
    const uint16_t n = (uint16_t) h.size();
    o.write((const char*) &n, 2);
    o.write(h.data(), (std::streamsize) h.size());
    o.write((const char*) v.data(), (std::streamsize) (v.size() * 4));
}

std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// a uint8 [T][H][W][3] .npy (version 1, C order)
bool load_frames(const std::string& p, std::vector<Rgb>& frames) {
    const std::vector<uint8_t> b = slurp(p);
    if (b.size() < 10 || std::memcmp(b.data(), "\x93NUMPY", 6)) return false;
    const size_t hl = b[8] | (b[9] << 8);
    const std::string h(b.begin() + 10, b.begin() + 10 + (long) hl);
    if (h.find("'|u1'") == std::string::npos) return false;
    const size_t at = h.find("'shape': (");
    if (at == std::string::npos) return false;
    int t = 0, hh = 0, w = 0, c = 0;
    if (std::sscanf(h.c_str() + at + 10, "%d, %d, %d, %d", &t, &hh, &w, &c) != 4 || c != 3) return false;
    const size_t frame = (size_t) hh * w * 3;
    if (b.size() < 10 + hl + frame * t) return false;
    for (int i = 0; i < t; ++i) {
        Rgb f;
        f.w = w;
        f.h = hh;
        f.px.assign(b.begin() + 10 + (long) hl + (long) (frame * i), b.begin() + 10 + (long) hl + (long) (frame * (i + 1)));
        frames.push_back(std::move(f));
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int a0 = 1;
    const bool cpu = argc > 1 && std::strcmp(argv[1], "--cpu") == 0;
    if (cpu) ++a0;
    if (argc - a0 < 3) {
        std::fprintf(stderr, "usage: museglimmer_vision_parity [--cpu] PACK OUT_DIR NAME=IMAGE|NAME=FRAMES.npy ...\n");
        return 2;
    }
    Pack pack;
    std::string err;
    if (!open_pack(argv[a0], pack, err)) return std::fprintf(stderr, "open: %s\n", err.c_str()), 1;
    vision::Geometry g;
    if (!read_geometry(*pack.file.meta().get("gguf_kv"), pack.geo.n_embd, pack.geo.rms_eps, g, err))
        return std::fprintf(stderr, "geometry: %s\n", err.c_str()), 1;
    const int fd = basalt::platform::open_fd_utf8(argv[a0]);
    ImageEncoder enc;
    if (!cpu) {
        const TensorFind find = [&](const std::string& n, int& type, uint64_t& off, uint64_t& bytes) {
            const TensorRef* t = pack.find(n);
            if (!t) return false;
            type = t->type;
            off = t->offset;
            bytes = t->bytes;
            return true;
        };
        // BASALT_VISION_CACHE=disk|auto|dynamic|ram exercises the residency paths for the parity check (disk is ram
        // here: this encoder has no gather path)
        const char* vc = std::getenv("BASALT_VISION_CACHE");
        const std::string vcs = vc ? vc : "";
        const WeightResidency res = vcs == "dynamic" ? WeightResidency::Dynamic
                                   : vcs == "auto" ? WeightResidency::Auto
                                                   : WeightResidency::Ram;
        if (!enc.stage(g, fd, find, res, err)) return std::fprintf(stderr, "stage: %s\n", err.c_str()), 1;
    }
    for (int i = a0 + 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const size_t eq = arg.find('=');
        const std::string name = arg.substr(0, eq), path = arg.substr(eq + 1);
        // the frame pairs: a picture is one "pair" of itself
        std::vector<std::pair<Rgb, Rgb>> pairs;
        bool picture = true;
        if (path.size() > 4 && path.substr(path.size() - 4) == ".npy") {
            picture = false;
            std::vector<Rgb> frames;
            if (!load_frames(path, frames) || frames.empty()) return std::fprintf(stderr, "%s: not uint8 frames\n", path.c_str()), 1;
            const ImagePlan p = plan_video(frames[0].w, frames[0].h, g);
            const int c = g.video_cell();
            if (frames.size() % 2) frames.push_back(frames.back());
            for (size_t f = 0; f < frames.size(); f += 2)
                pairs.push_back({resize_lanczos(frames[f], p.w(c), p.h(c), Lanczos::Pillow),
                                 resize_lanczos(frames[f + 1], p.w(c), p.h(c), Lanczos::Pillow)});
        } else {
            const std::vector<uint8_t> bytes = slurp(path);
            basalt::vision::Image img;
            std::vector<uint8_t> alpha;
            if (!basalt::vision::decode_image(bytes.data(), bytes.size(), img, err, basalt::vision::kMaxImagePixels, &alpha))
                return std::fprintf(stderr, "%s: %s\n", path.c_str(), err.c_str()), 1;
            Rgb src;
            src.w = img.w;
            src.h = img.h;
            src.px = std::move(img.rgb);
            composite_white(src, alpha);
            const ImagePlan p = plan_image(src.w, src.h, g.max_image_tokens);
            Rgb pic = resize_lanczos(src, p.w(), p.h());
            pairs.push_back({pic, pic});
        }
        std::vector<float> pixels, rows, part, shuf, sh, pre, ph, ignore;
        const int pool = picture ? 1 : g.video_pool;
        for (auto& [fa, fb] : pairs) {
            patch_rows(fa, &fb, part);
            pixels.insert(pixels.end(), part.begin(), part.end());
            if (!cpu) {
                if (!enc.run(fa, picture ? nullptr : &fb, pool, part, err, &sh)) return std::fprintf(stderr, "run: %s\n", err.c_str()), 1;
                rows.insert(rows.end(), part.begin(), part.end());
                shuf.insert(shuf.end(), sh.begin(), sh.end());
                if (!picture) {
                    if (!enc.run(fa, &fb, 1, ignore, err, &ph)) return std::fprintf(stderr, "run: %s\n", err.c_str()), 1;
                    pre.insert(pre.end(), ph.begin(), ph.end());
                }
            }
        }
        const std::string base = std::string(argv[a0 + 1]) + "/" + name;
        const size_t sw = (size_t) 4 * g.width;
        save_npy(base + ".pixels.npy", pixels, {pixels.size() / 1176, 1176});
        if (!cpu) {
            save_npy(base + ".rows.npy", rows, {rows.size() / (size_t) g.text_width, (size_t) g.text_width});
            save_npy(base + ".shuffled.npy", shuf, {shuf.size() / sw, sw});
            if (!picture) {
                save_npy(base + ".prepool.npy", pre, {pre.size() / sw, sw});
                save_npy(base + ".grid.npy", {(float) pairs.size(), (float) (pairs[0].first.h / 14), (float) (pairs[0].first.w / 14),
                                              (float) pool}, {4});
            }
        }
        std::printf("%s: %zu frame group(s) of %dx%d px\n", name.c_str(), pairs.size(), pairs[0].first.w, pairs[0].first.h);
    }
    enc.release();
    basalt::platform::close_fd(fd);
    return 0;
}
