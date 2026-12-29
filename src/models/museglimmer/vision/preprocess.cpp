// src/models/museglimmer/vision/preprocess.cpp - see vision.hpp.
#include "models/museglimmer/vision/vision.hpp"

#include "basalt/model/pack_json.hpp"
#include "basalt/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace basalt::models::museglimmer::vision {

namespace {

// CPython's hash of a 2-tuple of small non-negative ints (Objects/tupleobject.c, the xxHash-style mix of 3.8 on).
uint64_t tuple_hash(int64_t a, int64_t b) {
    const uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P5 = 2870177450012600261ull;
    uint64_t acc = P5;
    for (const uint64_t lane : {(uint64_t) a, (uint64_t) b}) {
        acc += lane * P2;
        acc = (acc << 31) | (acc >> 33);
        acc *= P1;
    }
    acc += 2ull ^ (P5 ^ 3527539ull);
    if (acc == ~0ull) acc = 1546275796ull;
    return acc;
}

struct Cand {
    int h = 0, w = 0;
};

// set(product([fh, ch], [fw, cw])) in Python's iteration order: a set of up to four entries keeps its first table of 8
// slots, each entry at hash & 7 or, taken, the perturbed probe sequence of Objects/setobject.c.
std::vector<Cand> python_set(const std::vector<Cand>& items) {
    Cand slot[8];
    bool used[8] = {};
    for (const Cand& c : items) {
        const uint64_t hash = tuple_hash(c.h, c.w);
        uint64_t perturb = hash, i = hash & 7;
        while (true) {
            if (!used[i]) {
                used[i] = true;
                slot[i] = c;
                break;
            }
            if (slot[i].h == c.h && slot[i].w == c.w) break;   // already there
            perturb >>= 5;
            i = (i * 5 + 1 + perturb) & 7;
        }
    }
    std::vector<Cand> out;
    for (int i = 0; i < 8; ++i)
        if (used[i]) out.push_back(slot[i]);
    return out;
}

double sinc(double x) {
    if (x == 0.0) return 1.0;
    x *= 3.14159265358979323846;
    return std::sin(x) / x;
}

double lanczos(double x) { return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; }

using basalt::vision::Taps;

// One axis of the antialiased resize (aten's _compute_index_ranges_weights and Pillow's precompute_coeffs: the same Lanczos
// weights), the weights then rounded to int16 at the largest precision whose doubled largest weight stays below 2^15
// (torchvision) or to 22 bits (Pillow's normalize_coeffs_8bpc). An int16 weight is held in 22-bit units, the same sum.
Taps axis(int in, int out, Lanczos kind) {
    Taps a;
    const double scale = (double) in / (double) out;
    const double support = scale >= 1.0 ? 3.0 * scale : 3.0;
    const double inv = scale >= 1.0 ? 1.0 / scale : 1.0;
    a.ksize = (int) std::ceil(support) * 2 + 1;
    std::vector<double> wd((size_t) out * a.ksize, 0.0);
    a.start.resize(out);
    a.count.resize(out);
    double wmax = 0.0;
    for (int i = 0; i < out; ++i) {
        const double c = scale * (i + 0.5);
        const int xmin = std::max((int) (c - support + 0.5), 0);
        const int xmax = std::min((int) (c + support + 0.5), in);
        const int n = std::min(xmax - xmin, a.ksize);
        double total = 0.0;
        double* w = &wd[(size_t) i * a.ksize];
        for (int j = 0; j < n; ++j) {
            w[j] = lanczos((j + xmin - c + 0.5) * inv);
            total += w[j];
        }
        for (int j = 0; j < n; ++j) {
            if (total != 0.0) w[j] /= total;
            wmax = std::max(wmax, w[j]);
        }
        a.start[i] = xmin;
        a.count[i] = n;
        a.max_count = std::max(a.max_count, n);
    }
    int precision = Taps::kBits;   // Pillow's PRECISION_BITS (32 - 8 - 2)
    if (kind == Lanczos::Torchvision)
        for (precision = 0; precision < Taps::kBits; ++precision)
            if ((int) (0.5 + wmax * (double) (1 << (precision + 1))) >= (1 << 15)) break;
    a.w.resize(wd.size());
    const double one = (double) (1 << precision);
    for (size_t i = 0; i < wd.size(); ++i)
        a.w[i] = (int32_t) (wd[i] < 0 ? -0.5 + wd[i] * one : 0.5 + wd[i] * one) * (1 << (Taps::kBits - precision));
    return a;
}

}  // namespace

bool read_geometry(const core::Json& kv, int text_width, float text_eps, Geometry& g, std::string& err) {
    const std::string A = "museglimmer.vision.";
    std::string missing;
    auto num = [&](const char* k) {
        const core::Json* j = kv.get(A + k);
        if ((!j || !j->is_number()) && missing.empty()) missing = A + k;
        return j && j->is_number() ? j->num() : 0.0;
    };
    if (const auto* b = kv.get(A + "bf16")) g.bf16 = b->b;
    g.layers = (int) num("block_count");
    g.width = (int) num("embedding_length");
    g.ff = (int) num("feed_forward_length");
    g.heads = (int) num("attention.head_count");
    g.eps = (float) num("attention.layer_norm_epsilon");
    g.patch = (int) num("patch_size");
    g.merge = (int) num("merge_size");
    g.temporal = (int) num("temporal_patch_size");
    g.grid = (int) num("position_grid");
    g.theta = (float) num("rope.freq_base");
    g.proj_hidden = (int) num("projector_hidden_size");
    g.max_image_tokens = (int) num("max_image_tokens");
    g.max_frame_tokens = (int) num("max_video_frame_tokens");
    g.video_fps = num("video_fps");
    g.video_max_frames = (int) num("video_max_frames");
    const int ratio = (int) num("video_compression_ratio");
    for (g.video_pool = 1; (g.video_pool + 1) * (g.video_pool + 1) <= ratio; ++g.video_pool) {}
    const core::Json* f = kv.get(A + "full_attention_pattern");
    g.full = model::pack_json::bools(f);
    if ((!f || !f->is_array()) && missing.empty()) missing = A + "full_attention_pattern";
    g.text_width = text_width;
    g.text_eps = text_eps;
    if (!missing.empty()) {
        err = "the pack has no vision tower (" + missing + ")";
        return false;
    }
    if (g.layers < 1 || (int) g.full.size() != g.layers || g.heads < 1 || g.width != g.heads * 96 || g.width % 128 || g.ff % 128 ||
        g.patch != 14 || g.merge != 2 || g.temporal != 2 || g.grid < 1 || g.proj_hidden % 128 || g.proj_hidden < 128 ||
        g.max_image_tokens < 1 || g.max_frame_tokens < 1 || ratio < 1 || g.video_pool * g.video_pool != ratio || text_width % 128) {
        err = "a Muse Glimmer vision tower this engine does not run (heads of 96, 14-pixel patches, a 2 x 2 merge, 2-frame patches, "
              "a video compression ratio that is a square)";
        return false;
    }
    return true;
}

ImagePlan plan_image(int w, int h, int max_cells, int cell_px) {
    const double cell = cell_px;
    double ih = h / cell, iw = w / cell;
    const double ratio = ih > 0 ? iw / ih : 1.0;
    if (ih * iw > max_cells) {
        ih = std::pow(max_cells / ratio, 0.5);
        iw = ih * ratio;
    }
    const int fh = (int) std::floor(ih), ch = (int) std::ceil(ih), fw = (int) std::floor(iw), cw = (int) std::ceil(iw);
    std::vector<Cand> all = python_set({{fh, fw}, {fh, cw}, {ch, fw}, {ch, cw}}), ok;
    for (const Cand& c : all)
        if (c.h >= 1 && c.w >= 1 && (int64_t) c.h * c.w <= max_cells) ok.push_back(c);
    if (ok.empty()) ok.push_back({std::max(1, (int) std::nearbyint(ih)), std::max(1, (int) std::nearbyint(iw))});
    const double want = (double) h / (double) w;
    const Cand* best = &ok[0];
    double bd = std::fabs((double) best->h / best->w - want);
    for (const Cand& c : ok) {   // min() keeps the first of equal keys
        const double d = std::fabs((double) c.h / c.w - want);
        if (d < bd) {
            bd = d;
            best = &c;
        }
    }
    ImagePlan p;
    p.rows = best->h;
    p.cols = best->w;
    return p;
}

ImagePlan plan_video(int w, int h, const Geometry& g) { return plan_image(w, h, g.max_frame_tokens, g.video_cell()); }

void composite_white(Rgb& img, const std::vector<uint8_t>& alpha) {
    if (alpha.empty()) return;
    // Pillow's ImagingAlphaComposite over an opaque white destination: coef1 = a * 128, coef2 = (255 - a) * 128
    for (size_t i = 0; i < alpha.size(); ++i) {
        const uint32_t a = alpha[i];
        if (a == 0) {
            img.px[i * 3] = img.px[i * 3 + 1] = img.px[i * 3 + 2] = 255;
            continue;
        }
        for (int c = 0; c < 3; ++c) {
            const uint32_t t = ((uint32_t) img.px[i * 3 + c] * a * 128u + 255u * (255u - a) * 128u) + (0x80u << 7);
            img.px[i * 3 + c] = (uint8_t) (((((t >> 8) + t) >> 8)) >> 7);
        }
    }
}

Rgb resize_lanczos(Rgb src, int ow, int oh, Lanczos kind) {
    if (ow == src.w && oh == src.h) return src;
    basalt::vision::Image r = basalt::vision::resample({src.w, src.h, std::move(src.px)}, ow, oh,
                                                       [kind](int in, int out) { return axis(in, out, kind); });
    return {r.w, r.h, std::move(r.rgb)};
}

void patch_rows(const Rgb& a, const Rgb* b, std::vector<float>& out) {
    const int P = 14, gh = a.h / P, gw = a.w / P, row = 2 * 3 * P * P;
    out.assign((size_t) gh * gw * row, 0.f);
    for (int py = 0; py < gh; ++py)
        for (int px = 0; px < gw; ++px) {
            float* o = &out[((size_t) py * gw + px) * row];
            for (int t = 0; t < 2; ++t) {
                const Rgb& f = (t == 1 && b) ? *b : a;
                for (int c = 0; c < 3; ++c)
                    for (int y = 0; y < P; ++y)
                        for (int x = 0; x < P; ++x) {
                            const float v = f.px[((size_t) (py * P + y) * f.w + px * P + x) * 3 + c];
                            o[((t * 3 + c) * P + y) * P + x] = (v - 127.5f) / 127.5f;
                        }
            }
        }
}

void window_order(int gh, int gw, int window, std::vector<int32_t>& order, std::vector<int>& windows) {
    order.clear();
    windows.clear();
    const int nh = (gh + window - gh % window) / window, nw = (gw + window - gw % window) / window;   // the reference pads a
    for (int wy = 0; wy < nh; ++wy)                                                                   // whole extra window
        for (int wx = 0; wx < nw; ++wx) {
            int count = 0;
            for (int y = wy * window; y < std::min(gh, (wy + 1) * window); ++y)
                for (int x = wx * window; x < std::min(gw, (wx + 1) * window); ++x) {
                    order.push_back(y * gw + x);
                    ++count;
                }
            if (count) windows.push_back(count);
        }
}

double sample_rate(double asked, const Geometry& g) { return asked > 0 ? asked : g.video_fps; }

std::vector<int64_t> sample_frames(int64_t total, double src_fps, double fps, int max_frames, int temporal) {
    if (src_fps <= 0) src_fps = 24;
    int64_t n = std::min<int64_t>({(int64_t) (total * fps / src_fps), (int64_t) max_frames, total});
    n = std::max<int64_t>(temporal, n / temporal * temporal);
    n = std::min(n, total);
    std::vector<int64_t> idx;
    if (n <= 0) return idx;
    // torch.linspace(0, total - 1, n, dtype=float64), then truncated: start + i * step, the second half from the end
    const double start = 0.0, end = (double) (total - 1);
    const double step = n > 1 ? (end - start) / (double) (n - 1) : 0.0;
    const int64_t half = n / 2;
    for (int64_t i = 0; i < n; ++i) {
        const double v = i < half ? start + step * (double) i : end - step * (double) (n - 1 - i);
        idx.push_back((int64_t) v);
    }
    return idx;
}

std::string group_label(double t) {
    char b[64];
    std::snprintf(b, sizeof b, "Time: %.1fs", t);
    return b;
}

}  // namespace basalt::models::museglimmer::vision
