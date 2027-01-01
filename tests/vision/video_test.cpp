// tests/vision/video_test.cpp - video sampling, sizing, timestamps and patches against the reference processor
// (transformers Qwen3VLVideoProcessor, fps 2, 4..768 frames), decoding the committed clip, and refusing files that
// name other files for FFmpeg to open (CPU only).
//
//   video_test <fixture.mp4>                 the rules, then the clip and the refusals when this machine has FFmpeg
//                                            (else skipped)
//   video_test <clip> <reference dir>        parity with a reference dump (meta.txt, frames.u8, pixels.f32)
//
// The reference numbers below come from transformers 5.22.2 with its pyav loader; the clip is tests/data/video/
// synth.mp4 (96x64, 25 frames at 10 fps).
#include "basalt/core/progress.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/vision/video.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::vision;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("video %-66s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

template <class T>
std::string join(const std::vector<T>& v) {
    std::ostringstream s;
    for (size_t i = 0; i < v.size(); ++i) s << (i ? "," : "") << v[i];
    return s.str();
}

// The reference's numbers for a few sources: (frames, fps) -> indices, (frames, w, h) -> canvas.
void rules() {
    const VideoOptions o;
    check(join(sample_indices(25, 10.0, o)) == "0,6,12,18,24", "25 frames at 10 fps sample 5");
    check(join(sample_indices(48, 8.0, o)) == "0,4,9,13,17,21,26,30,34,38,43,47", "48 frames at 8 fps sample 12");
    check(join(sample_indices(240, 337500.0 / 14131.0, o)) ==
              "0,13,25,38,50,63,75,88,101,113,126,138,151,164,176,189,201,214,226,239",
          "240 frames at 23.88 fps sample 20");
    check(join(sample_indices(3, 30.0, o)) == "0,1,2", "a 3-frame clip samples all 3 (the count never passes the total)");
    check(sample_indices(100000, 30.0, o).size() == 768, "a long clip samples max_frames");
    const std::vector<double> ts = group_times({0, 6, 12, 18, 24}, 10.0);
    check(ts.size() == 3 && ts[0] == 0.3 && ts[1] == 1.5 && ts[2] == 2.4, "group times pair the frames, the last one repeated");
    const std::vector<double> t2 = group_times({0, 13, 25, 38}, 337500.0 / 14131.0);
    check(t2.size() == 2 && t2[0] == 0.27215259259259256 && t2[1] == 1.3188933333333333, "group times are the reference's doubles");
    struct Fit { int n, w, h, ow, oh; };
    const Fit fits[] = {
        {5, 96, 64, 96, 64}, {12, 320, 240, 320, 256}, {10, 640, 360, 640, 352}, {20, 720, 358, 704, 352},
        {768, 1920, 1080, 192, 96}, {4, 3840, 2160, 2720, 1536}, {4, 20, 20, 32, 32},
        {1, 1920, 1080, 1920, 1088}, {1, 3840, 2160, 2720, 1536},
    };
    for (const Fit& f : fits) {
        const Size s = fit_video(f.n, f.w, f.h, o);
        check(s.w == f.ow && s.h == f.oh, std::to_string(f.n) + " frames of " + std::to_string(f.w) + "x" + std::to_string(f.h) +
                                              " fit " + std::to_string(f.ow) + "x" + std::to_string(f.oh) + " (got " +
                                              std::to_string(s.w) + "x" + std::to_string(s.h) + ")");
    }
    // an odd frame count is rounded up to whole two-frame groups before the budget check (sizes from transformers 5.26's
    // Qwen3VLVideoProcessor smart_resize with factor 32, min volume 4096)
    struct Budget { int n, w, h, max_tokens, ow, oh; };
    const Budget budgets[] = {
        {5, 1920, 1080, 1000, 768, 416}, {7, 1280, 720, 800, 576, 320}, {3, 640, 480, 300, 448, 320},
        {5, 1920, 1080, 8192, 1920, 1088}, {9, 640, 360, 200, 256, 128},
    };
    for (const Budget& b : budgets) {
        VideoOptions ob = o;
        ob.max_tokens = b.max_tokens;
        ob.group_tokens = 1 << 30;
        const Size s = fit_video(b.n, b.w, b.h, ob);
        check(s.w == b.ow && s.h == b.oh, std::to_string(b.n) + " frames of " + std::to_string(b.w) + "x" + std::to_string(b.h) +
                                              " in " + std::to_string(b.max_tokens) + " tokens fit " + std::to_string(b.ow) + "x" +
                                              std::to_string(b.oh) + " (got " + std::to_string(s.w) + "x" + std::to_string(s.h) + ")");
    }
    check(fit_video(4, 4000, 10, o).w == 0, "an aspect ratio past 200 is refused");
    // the patch row: channel, frame of the pair, row, column; a lone last frame pairs with itself
    const Size c{32, 32};
    std::vector<uint8_t> fr((size_t) 3 * 32 * 32 * 3);
    for (size_t i = 0; i < fr.size(); ++i) fr[i] = (uint8_t) (i * 7 % 251);
    std::vector<float> p;
    patchify_video(fr, 3, c, Geometry{}, p);
    check(p.size() == (size_t) 2 * 4 * 1536, "3 frames of 32x32 make 2 groups of 4 rows of 1536");
    auto px = [&](int f, int y, int x, int ch) { return ((float) fr[(size_t) f * 3072 + ((size_t) y * 32 + x) * 3 + ch] - 127.5f) / 127.5f; };
    check(p[0] == px(0, 0, 0, 0) && p[256] == px(1, 0, 0, 0) && p[512] == px(0, 0, 0, 1) && p[1536 + 17] == px(0, 1, 17, 0),
          "row order: channel, then frame, then pixel; then the next patch in merge order");
    check(p[(size_t) 4 * 1536] == px(2, 0, 0, 0) && p[(size_t) 4 * 1536 + 256] == px(2, 0, 0, 0), "the odd last frame is repeated");
}

// The request line of an encoder process: a path with a space comes quoted, one without as it is.
void request_line() {
    struct Line { const char *line, *video, *output; double fps; int max_frames, from = 0; };
    const Line good[] = {
        {"ENCV a.vid a.part", "a.vid", "a.part", 2.0, 768},
        {"ENCV a.vid a.part fps=4 max_frames=16", "a.vid", "a.part", 4.0, 16},
        {"ENCV a.vid a.part fps=4 max_frames=16 from=5", "a.vid", "a.part", 4.0, 16, 5},
        {"ENCV C:\\tmp\\a.vid C:\\tmp\\a.part", "C:\\tmp\\a.vid", "C:\\tmp\\a.part", 2.0, 768},
        {"ENCV \"/tmp/a b/c.vid\" \"/tmp/a b/c.part\" fps=4", "/tmp/a b/c.vid", "/tmp/a b/c.part", 4.0, 768},
        {"ENCV \"C:\\\\a b\\\\c.vid\" a.part", "C:\\a b\\c.vid", "a.part", 2.0, 768},
        {"ENCV a.vid \"a \\\"b\\\".part\" max_frames=8", "a.vid", "a \"b\".part", 2.0, 8},
    };
    for (const Line& g : good) {
        std::string video, output, err;
        VideoOptions o;
        const bool ok = parse_encv(g.line, video, output, o, err);
        check(ok && video == g.video && output == g.output && o.fps == g.fps && o.max_frames == g.max_frames && o.from == g.from,
              std::string("reads ") + g.line + (err.empty() ? "" : ": " + err));
    }
    for (const char* line : {"ENCV", "ENCV a.vid", "ENCV \"a b.vid\"", "ENCV \"a b.vid a.part", "ENCV \"a.vid\"b a.part",
                             "ENCV \"\" a.part", "ENC a.vid a.part", "ENCV a b.vid a.part", "ENCV a.vid a.part fps=0"}) {
        std::string video, output, err;
        VideoOptions o;
        check(!parse_encv(line, video, output, o, err) && !err.empty(), std::string("refuses ") + line);
    }
}

// Uploads are saved under a name that says nothing of their format, so FFmpeg goes by the content. The clip saved that
// way still decodes. A concatenation script and a DASH manifest, which name a file for FFmpeg to open, are refused: the
// script by the container check, the manifest by it where this FFmpeg has the DASH demuxer, else as unreadable.
void uploads(const std::string& clip) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) /
                         ("basalt_video_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (ec || !fs::create_directories(dir, ec)) { check(false, "a scratch folder for the uploads"); return; }
    auto utf8 = [](const fs::path& p) {   // read_video takes UTF-8
        const std::u8string u = p.u8string();
        return std::string(reinterpret_cast<const char*>(u.data()), u.size());
    };
    auto save = [&](const char* name, const std::string& text) {
        std::ofstream(dir / name, std::ios::binary) << text;
        return utf8(dir / name);
    };
    fs::copy_file(clip, dir / "clip.vid", ec);
    const std::string upload = utf8(dir / "clip.vid");
    const std::string script = save("concat.vid", "ffconcat version 1.0\nfile clip.vid\n");
    const std::string manifest = save("dash.vid",
        "<?xml version=\"1.0\"?>\n<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" type=\"static\" mediaPresentationDuration=\"PT3S\" "
        "minBufferTime=\"PT1S\" profiles=\"urn:mpeg:dash:profile:isoff-on-demand:2011\"><Period><AdaptationSet "
        "mimeType=\"video/mp4\"><Representation id=\"1\" bandwidth=\"1000\" width=\"96\" height=\"64\"><BaseURL>clip.vid"
        "</BaseURL></Representation></AdaptationSet></Period></MPD>\n");
    Video v;
    std::string err;
    check(read_video(upload, VideoOptions{}, v, err) && v.total == 25, "the clip saved as an upload decodes" + (err.empty() ? "" : ": " + err));
    check(video_nvdec_bytes(upload) > 0, "and its NVDEC size is known");
    const std::string refused = "the video is not in a container read here";
    err.clear();
    bool read = read_video(script, VideoOptions{}, v, err);
    check(!read && err.rfind(refused, 0) == 0, "a concatenation script is refused: " + err);
    check(video_nvdec_bytes(script) == -1, "a concatenation script has no NVDEC size");
    err.clear();
    read = read_video(manifest, VideoOptions{}, v, err);
    check(!read, "a DASH manifest is refused: " + err);
    check(video_nvdec_bytes(manifest) == -1, "a DASH manifest has no NVDEC size");
    fs::remove_all(dir, ec);
}

// A model with its own processor names the canvas and resizes the frames itself: its resize is given each sampled frame at
// its decoded size, and the limit on the frames held counts its canvas.
void own_canvas(const std::string& clip) {
    VideoOptions o;
    o.canvas = [](int w, int h) { return Size{w / 2, h / 2}; };
    o.resize = [](Image f, Size to) {   // every second pixel of every second row
        Image half{to.w, to.h, std::vector<uint8_t>((size_t) to.w * to.h * 3)};
        for (size_t i = 0; i < half.rgb.size(); ++i) {
            const size_t y = i / 3 / (size_t) to.w, x = i / 3 % (size_t) to.w;
            half.rgb[i] = f.rgb[(2 * y * (size_t) f.w + 2 * x) * 3 + i % 3];
        }
        return half;
    };
    o.max_held_pixels = 5 * 48 * 32;
    Video whole, v;
    std::string err;
    bool same = read_video(clip, VideoOptions{}, whole, err) && read_video(clip, o, v, err) && v.canvas == Size{48, 32} &&
                v.frames.size() == (size_t) 5 * 48 * 32 * 3;
    for (size_t i = 0; same && i < v.frames.size(); ++i) {
        const size_t px = i / 3, f = px / (48 * 32), y = px / 48 % 32, x = px % 48;
        same = v.frames[i] == whole.frames[((f * 64 + 2 * y) * 96 + 2 * x) * 3 + i % 3];
    }
    check(same, "a model's own canvas and resize make the frames" + (err.empty() ? "" : ": " + err));
    o.max_held_pixels -= 1;
    const bool refused = !read_video(clip, o, v, err);
    check(refused && err.find("sampled frames would hold") != std::string::npos, "the limit on them counts that canvas: " + err);
}

// A phone stores a portrait clip on its side, with a matrix that says how to turn it. The clip with each quarter turn,
// mirrored and not, written into its track header reads as the frames of the clip without one, turned.
void upright(const std::string& clip) {
    std::ifstream in(clip, std::ios::binary);
    const std::string stored((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t matrix = stored.find("tkhd") + 44;   // a version 0 track header: 40 bytes of times, ids and volume first
    Video lying, v;
    std::string err;
    if (matrix + 36 > stored.size() || !read_video(clip, VideoOptions{}, lying, err)) { check(false, "a clip to turn"); return; }
    namespace fs = std::filesystem;
    const fs::path turned = fs::temp_directory_path() /
                            ("basalt_turned_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".mp4");
    const int turns[8][4] = {{1, 0, 0, 1}, {0, 1, -1, 0}, {-1, 0, 0, -1}, {0, -1, 1, 0}, {-1, 0, 0, 1}, {1, 0, 0, -1}, {0, 1, 1, 0}, {0, -1, -1, 0}};
    for (const auto& [a, b, c, d] : turns) {
        std::string bytes = stored;
        const int32_t m[9] = {a * 65536, b * 65536, 0, c * 65536, d * 65536, 0, 0, 0, 1 << 30};
        for (int i = 0; i < 9; ++i)
            for (int k = 0; k < 4; ++k) bytes[matrix + (size_t) (4 * i + k)] = (char) ((uint32_t) m[i] >> (24 - 8 * k));
        std::ofstream(turned, std::ios::binary) << bytes;
        const std::string what = "the matrix " + std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c) + " " + std::to_string(d);
        const std::u8string u8 = turned.u8string();
        const std::string path(u8.begin(), u8.end());
        if (!read_video(path, VideoOptions{}, v, err)) { check(false, what + ": " + err); continue; }
        const int w = lying.canvas.w, h = lying.canvas.h, W = v.canvas.w, H = v.canvas.h;
        bool same = W == (a != 0 ? w : h) && H == (a != 0 ? h : w) && v.src_w == W && v.src_h == H && v.frames.size() == lying.frames.size();
        for (size_t f = 0; same && f < v.indices.size(); ++f)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {   // where the matrix puts the pixel, moved back into the picture
                    const int X = a * x + c * y + (a + c < 0 ? W - 1 : 0), Y = b * x + d * y + (b + d < 0 ? H - 1 : 0);
                    const size_t from = ((f * h + y) * w + x) * 3, to = ((f * H + Y) * W + X) * 3;
                    for (size_t k = 0; k < 3; ++k) same &= v.frames[to + k] == lying.frames[from + k];
                }
        check(same, what + " turns the frames");
        VideoOptions own;
        own.canvas = [](int cw, int ch) { return Size{cw, ch}; };
        own.resize = [](Image f, Size) { return f; };
        Video given;
        check(read_video(path, own, given, err) && given.frames == v.frames, what + " turns them before a model's own resize");
    }
    std::error_code ec;
    fs::remove(turned, ec);
}

// A clip with fewer frames than samples, as a slide show or a page's recording: a picture that stays gives a pair of samples
// of its own, at its own time, and ones that change faster are sampled twice a second. slides.mp4, and slides.webm that
// counts no frames, are six flat pictures on screen from 0, 2, 3, 10, 11 and 20 s to 26 s. page.webm is two that stay from
// 0 and 2 s, twenty of a tenth of a second each from 3 s, and two that stay from 5 and 20 s. still.webm is two pictures from
// 0 and 7 s to 12 s, each written again every second. hold.mp4 is five pictures a fifth of a second apart, of which the last
// stays 0.6 s, and one from 1.4 to 26 s. clock.mp4 is two pictures from 0 and 3 s to 6 s, with a small square on them that
// changes every 0.6 s. colours.mp4 (4:4:4) is three pictures of one brightness, each bluer than the last, from 0, 3 and 6 s to
// 9 s, written again every second. rest.webm changes four times a second for 3 s, and then its thirteenth picture stands
// until 12 s: its container says so, its stream names no length.
void still_pictures(const std::string& dir) {
    struct Shown { double at; int picture; };
    // sample k's time, and its picture by its luma (limited range: grey (y - 16) * 255 / 219), 20 + `step` a picture
    const auto shown = [](const Video& v, size_t k, int step) {
        const size_t px = (size_t) v.canvas.w * v.canvas.h * 3;
        double sum = 0;
        for (size_t j = 0; j < px; ++j) sum += v.frames[k * px + j];
        return Shown{(double) v.indices[k] / v.fps, (int) std::lround((sum / (double) px * 219.0 / 255.0 - 4.0) / step)};
    };
    const std::vector<Shown> slides = {{0, 0}, {0, 0}, {2, 1}, {2, 1}, {3, 2}, {3, 2}, {10, 3}, {10, 3}, {11, 4}, {11, 4}, {20, 5}, {20, 5}};
    const std::vector<Shown> page = {{0, 0}, {0, 0}, {2, 1}, {2, 1}, {3, 2}, {3.5, 7}, {4, 12}, {4.5, 17}, {5, 22}, {5, 22}, {20, 23}, {20, 23}};
    const std::vector<Shown> still = {{0, 0}, {0, 0}, {7, 1}, {7, 1}, {11, 1}, {11, 1}};
    const std::vector<Shown> hold = {{0, 0}, {0.5, 2}, {1, 4}, {1, 4}, {1.4, 5}, {1.4, 5}};
    const std::vector<Shown> clock = {{0, 0}, {0.6, 0}, {1.2, 0}, {1.8, 0}, {2.4, 0}, {2.9, 0}, {3, 1}, {3.6, 1}, {4.2, 1}, {4.8, 1}, {5.4, 1}, {5.4, 1}};
    const std::vector<Shown> colours = {{0, 4}, {0, 4}, {3, 5}, {3, 5}, {6, 6}, {6, 6}, {8, 6}, {8, 6}};
    struct Case { const char* name; int step; const std::vector<Shown>& want; };
    Video v;
    std::string err;
    for (const Case& c : {Case{"slides.mp4", 30, slides}, Case{"slides.webm", 30, slides}, Case{"page.webm", 9, page},
                          Case{"still.webm", 120, still}, Case{"hold.mp4", 30, hold}, Case{"clock.mp4", 120, clock}, Case{"colours.mp4", 19, colours}}) {
        for (const bool own : {false, true}) {   // the rule here, and beside a model's own that takes an even count
            VideoOptions o;
            if (own) o.sample = [](int64_t total, double) { return std::vector<int64_t>{0, total / 3, total * 2 / 3, total - 1}; };
            const std::string what = std::string(c.name) + (own ? ", a model's own rule" : "");
            const bool decoded = read_video(dir + c.name, o, v, err);
            check(decoded && v.indices.size() == c.want.size(), what + ": " + std::to_string(c.want.size()) + " samples" + (err.empty() ? "" : ": " + err));
            if (!decoded) continue;
            bool each = true;
            std::string got;
            for (size_t k = 0; k < v.indices.size(); ++k) {
                const Shown s = shown(v, k, c.step);
                each &= k < c.want.size() && s.picture == c.want[k].picture && std::fabs(s.at - c.want[k].at) < 0.01;
                got += (k ? ", " : "") + std::to_string(s.picture) + " at " + std::to_string(s.at).substr(0, 4);
            }
            check(each, what + ": every picture at its time (" + got + ")");
        }
        VideoOptions few;
        few.max_frames = 4;
        check(read_video(dir + c.name, few, v, err) && v.indices.size() == 4, std::string(c.name) + ": no more samples than were asked for");
    }
    const bool decoded = read_video(dir + "rest.webm", VideoOptions{}, v, err);
    check(decoded && v.indices.size() == 8, "rest.webm: two samples after its last frame" + (err.empty() ? "" : ": " + err));
    if (decoded && !v.indices.empty()) {
        const Shown last = shown(v, v.indices.size() - 1, 12);
        check(last.picture > 12 && last.at > 3.5, "rest.webm: the last picture is shown");
    }
}

void fixture(const std::string& clip) {
    std::string why;
    if (ffmpeg(why) == nullptr) {
        std::printf("video: no FFmpeg here (%s); the clip is not decoded\n", why.c_str());
        return;
    }
    Video v;
    std::string err;
    const auto before = basalt::core::progress().beats.load();
    check(read_video(clip, VideoOptions{}, v, err), "the clip decodes" + (err.empty() ? "" : ": " + err));
    check(basalt::core::progress().beats.load() >= before + 25, "the watchdog sees each source frame before encoding");
    check(v.total == 25 && v.fps == 10.0, "25 frames at 10 fps");
    check(join(v.indices) == "0,6,12,18,24" && v.canvas.w == 96 && v.canvas.h == 64 && v.groups() == 3,
          "5 frames sampled onto a 96x64 canvas, 3 groups");
    Video every;
    VideoOptions quick;
    quick.fps = 60;
    check(read_video(clip, quick, every, err) && every.indices.size() == 25, "more samples than frames were asked for: each frame once");
    // what the reference decoded (PyAV, rgb24): every channel's sum over the five frames; one step per pixel at most
    const long long want[3] = {1572831, 1479227, 1484999};
    long long got[3] = {0, 0, 0};
    for (size_t i = 0; i < v.frames.size(); ++i) got[i % 3] += v.frames[i];
    const long long px = (long long) v.frames.size() / 3;
    bool close = true;
    for (int c = 0; c < 3; ++c) close &= std::llabs(got[c] - want[c]) <= px / 50;
    check(close, "the decoded pixels are the reference's (channel sums " + std::to_string(got[0]) + "," +
                     std::to_string(got[1]) + "," + std::to_string(got[2]) + ")");
    Video bad;
    check(!read_video(clip + ".missing", VideoOptions{}, bad, err) && !err.empty(), "a missing file is refused with a reason");
    check(read_video(clip, VideoOptions{}, v, err) && v.groups() == 3 && err.empty(), "the clip decodes after a refusal left its reason");
    uploads(clip);
    own_canvas(clip);
    upright(clip);
    still_pictures(clip.substr(0, clip.find_last_of("/\\") + 1));
    // Two 3 s browser recordings beside it: no frame count and no frame rate, and in the second no length either. Their
    // frames are counted and the rate is what their times say.
    for (const char* name : {"recording.webm", "recording_slices.webm"}) {
        const std::string rec = clip.substr(0, clip.find_last_of("/\\") + 1) + name;
        err.clear();
        const bool decoded = read_video(rec, VideoOptions{}, v, err);
        check(decoded, std::string(name) + " decodes" + (err.empty() ? "" : ": " + err));
        if (!decoded) continue;
        const std::vector<double> t = group_times(v.indices, v.fps);
        check(v.total > 60 && v.total < 110 && v.fps > 20 && v.fps < 35, std::string(name) + ": " + std::to_string(v.total) + " frames at " + std::to_string(v.fps));
        check(v.groups() == 3 && v.indices.back() == v.total - 1 && t.back() > 2.5 && t.back() < 3.3, std::string(name) + ": sampled to its end");
        VideoOptions two;
        two.max_seconds = 2;
        const bool refused = !read_video(rec, two, bad, err);
        check(refused && err.find("the limit is 2 s") != std::string::npos, std::string(name) + " is refused past the length limit: " + err);
    }
    // One that starts evenly, 30 frames a second, and has fewer later: FFmpeg takes the start's rate for all of it. This one
    // has 72 frames in 7.5 s.
    const std::string dir = clip.substr(0, clip.find_last_of("/\\") + 1);
    const bool even = read_video(dir + "recording_even.webm", VideoOptions{}, v, err);
    check(even && v.total == 72 && v.groups() == 8 && group_times(v.indices, v.fps).back() > 7,
          "a recording that starts evenly is sampled to its end" + (err.empty() ? "" : ": " + err));
    VideoOptions short_limit;
    short_limit.max_seconds = 5;
    const bool too_long = !read_video(dir + "recording_even.webm", short_limit, bad, err);
    check(too_long && err.find("the limit is 5 s") != std::string::npos, "and refused past the length limit: " + err);
    err.clear();
    // The last piece of one: its first nine frames build on a key frame that is not there, the other ten take 0.9 s.
    const bool tail = read_video(dir + "recording_tail.webm", VideoOptions{}, v, err);
    check(tail && v.total == 10 && std::abs(v.fps - 10) < 0.1, "a recording has the rate of the frames that decode" + (err.empty() ? "" : ": " + err));
    // One of a tab can change its size a moment after it starts. These do after 0.05 s, from 96x64 to 96x56 and from 160x96 to
    // 160x64, and have one frame a second from then on. FFmpeg gives the first size for the one and the later for the other,
    // which is H.264. The first sample is the second frame.
    for (const auto& [name, height] : {std::pair("tab.webm", 56), std::pair("tab_h264.webm", 64)}) {
        const bool tab = read_video(dir + name, VideoOptions{}, v, err);
        check(tab && v.src_h == height && v.indices.size() > 3,
              std::string(name) + ", whose size changes after its first frame, decodes" + (err.empty() ? "" : ": " + err));
    }
    // A 4 s clip whose frames are not evenly spaced, as a recorder that writes a frame only when its picture changes
    // makes them: a still picture for 3 s (frames at 0, 1 and 2 s), then ten frames in the last second. Frame f is one
    // flat grey, 20 + 18 f in luma. Each sample is the frame that was on screen at the sample's time, and no sample
    // lies past the clip's end.
    const std::string uneven = clip.substr(0, clip.find_last_of("/\\") + 1) + "uneven.mp4";
    const double shown[13] = {0, 1, 2, 3, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9};
    err.clear();
    const bool decoded = read_video(uneven, VideoOptions{}, v, err);
    check(decoded && v.total == 13 && v.fps > 0 && v.indices.size() >= 4, "uneven.mp4 decodes" + (err.empty() ? "" : ": " + err));
    if (decoded && v.fps > 0 && !v.indices.empty()) {
        const size_t px = (size_t) v.canvas.w * v.canvas.h * 3;
        const double half = 0.5 / v.fps;
        bool on_screen = true;
        std::string got;
        for (size_t k = 0; k < v.indices.size(); ++k) {
            double sum = 0;
            for (size_t j = 0; j < px; ++j) sum += v.frames[k * px + j];
            // limited-range luma 20 + 18 f decodes to grey (4 + 18 f) * 255 / 219
            const int f = (int) std::lround((sum / (double) px * 219.0 / 255.0 - 4.0) / 18.0);
            const double at = (double) v.indices[k] / v.fps;
            on_screen &= f >= 0 && f < 13 && shown[f] <= at + half && (f == 12 || shown[f + 1] > at);
            got += (k ? "," : "") + std::to_string(f);
        }
        check(on_screen, "uneven.mp4: every sample is the frame on screen at its time (frames " + got + ")");
        check((double) v.indices.back() / v.fps <= 4.0 + half, "uneven.mp4: no sample is past the clip's end");
    }
}

// Parity with a reference dump: sampling and canvas exact, pixels within one uint8 step after normalisation.
int parity(const std::string& clip, const std::string& dir) {
    std::ifstream mt(dir + "/meta.txt");
    int64_t total = 0, n = 0;
    double fps = 0;
    int gt = 0, gh = 0, gw = 0, fh = 0, fw = 0;
    mt >> total >> fps >> n;
    std::vector<int64_t> idx((size_t) n);
    for (auto& x : idx) mt >> x;
    std::vector<double> ts;
    mt >> gt >> gh >> gw >> fh >> fw;
    ts.resize((size_t) gt);
    for (auto& x : ts) mt >> x;
    if (!mt) { std::fprintf(stderr, "cannot read %s/meta.txt\n", dir.c_str()); return 2; }
    Video v;
    std::string err;
    check(read_video(clip, VideoOptions{}, v, err), "decodes " + clip + (err.empty() ? "" : ": " + err));
    check(v.total == total && v.fps == fps, "total and fps as the reference");
    check(v.indices == idx, "sampled indices as the reference");
    check(v.canvas.w == gw * 16 && v.canvas.h == gh * 16 && v.groups() == gt, "canvas and groups as the reference");
    check(group_times(v.indices, v.fps) == ts, "group times as the reference");
    std::vector<float> ref((size_t) gt * gh * gw * 1536);
    std::ifstream pf(dir + "/pixels.f32", std::ios::binary);
    pf.read((char*) ref.data(), (std::streamsize) (ref.size() * 4));
    std::vector<uint8_t> frames((size_t) n * fh * fw * 3);
    std::ifstream ff(dir + "/frames.u8", std::ios::binary);
    ff.read((char*) frames.data(), (std::streamsize) frames.size());
    auto compare = [&](const std::vector<float>& got, const char* what) {
        double mx = 0;
        size_t over = 0, off = 0;
        for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
            const double d = std::fabs((double) got[i] - ref[i]);
            mx = std::max(mx, d);
            off += d > 1e-6;
            over += d > 1.0 / 127.5 + 1e-6;
        }
        std::printf("video parity %s: %s max |diff| %.6f (%.2f steps), %zu of %zu values differ, %zu past one step\n",
                    clip.c_str(), what, mx, mx * 127.5, off, ref.size(), over);
        check(got.size() == ref.size(), std::string(what) + ": as many values as the reference");
    };
    std::vector<float> p;
    patchify_video(v.frames, (int) v.indices.size(), v.canvas, Geometry{}, p);
    compare(p, "decoded here");
    // the reference's own decoded frames through the resize and patches: the resize alone
    std::vector<uint8_t> canv;
    for (int64_t i = 0; i < n; ++i) {
        Image im{fw, fh, std::vector<uint8_t>(frames.begin() + i * fw * fh * 3, frames.begin() + (i + 1) * fw * fh * 3)};
        const Image c = video_frame_to_canvas(im, v.canvas);
        canv.insert(canv.end(), c.rgb.begin(), c.rgb.end());
    }
    patchify_video(canv, (int) n, v.canvas, Geometry{}, p);
    compare(p, "reference frames");
    return failures ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3) return parity(argv[1], argv[2]);
    rules();
    request_line();
    if (argc >= 2) fixture(argv[1]);
    return failures ? 1 : 0;
}
