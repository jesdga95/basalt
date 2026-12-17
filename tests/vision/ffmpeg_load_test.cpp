// tests/vision/ffmpeg_load_test.cpp - the run-time FFmpeg loader (CPU only, every platform).
//
// A release nobody ships loads nothing and the reason names the file looked for. Where the machine has FFmpeg the
// process's copy must be one row of the table, with its file named; where it has none, the reason is printed and
// the test still passes (CI runners carry no FFmpeg).
#include "basalt/platform/dynlib.hpp"
#include "basalt/vision/ffmpeg_api.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace basalt::vision;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("ffmpeg %-62s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

void open_policy() {
    struct Calls {
        int fail_at = 0, set = 0, open = 0, free = 0;
        bool format = false, protocol = false, freed = false;
    };
    static Calls calls;
    static int dictionary;
    Ffmpeg f;
    f.av_dict_set = [](ff::AVDictionary** opts, const char* key, const char* value, int) {
        ++calls.set;
        if (calls.set == calls.fail_at) return -12;
        *opts = reinterpret_cast<ff::AVDictionary*>(&dictionary);
        calls.format |= std::strcmp(key, "format_whitelist") == 0 && std::strstr(value, "mov,") != nullptr;
        calls.protocol |= std::strcmp(key, "protocol_whitelist") == 0 && std::strcmp(value, "file") == 0;
        return 0;
    };
    f.avformat_open_input = [](ff::AVFormatContext**, const char*, const ff::AVInputFormat*, ff::AVDictionary**) {
        ++calls.open;
        return -7;   // distinctive error, so the caller's result can be checked
    };
    f.av_dict_free = [](ff::AVDictionary** opts) {
        ++calls.free;
        calls.freed = (*opts == reinterpret_cast<ff::AVDictionary*>(&dictionary));
        *opts = nullptr;
    };
    for (int fail_at : {1, 2}) {
        calls = {};
        calls.fail_at = fail_at;
        ff::AVFormatContext* fmt = nullptr;
        const int r = f.open_video_input(&fmt, "clip.vid");
        check(r == -12 && calls.set == fail_at && calls.open == 0 && calls.free == 1 &&
              calls.freed == (fail_at == 2) && fmt == nullptr,
              "failed option " + std::to_string(fail_at) + " prevents opening the video and releases the dictionary");
    }
    calls = {};
    ff::AVFormatContext* fmt = nullptr;
    const int r = f.open_video_input(&fmt, "clip.vid");
    check(r == -7 && calls.set == 2 && calls.format && calls.protocol && calls.open == 1 && calls.free == 1 && calls.freed,
          "both restrictions are required before opening; the open error is preserved");
}
}  // namespace

int main() {
    open_policy();
    const ff::AbiRow none{"99", 99, 99, 99, 99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    Ffmpeg f;
    std::string why;
    check(!load_ffmpeg({none}, f, why), "a release nobody ships does not load");
    const std::string name = basalt::platform::DynLib::versioned_name("avformat", 99);
    check(why.find(name) != std::string::npos, "and the reason names " + name);

    std::string off;
    const Ffmpeg* sys = ffmpeg(off);
    const std::string line = video_line();
    std::printf("ffmpeg: %s\n", line.c_str());
    if (sys == nullptr) {
        check(line == "VIDEO off " + off, "no FFmpeg here: the line says off with the reason");
        return failures ? 1 : 0;
    }
    check((int) (sys->avformat_version() >> 16) == sys->abi.avformat,
          "the loaded release is a row of the table");
    check(!sys->path.empty(), "and the file it came from is named");
    check(line.rfind("VIDEO on FFmpeg ", 0) == 0, "the line says on with the release");
    check(sys->error_text(ff::kErrorEof).find("End of file") != std::string::npos, "FFmpeg's own text for AVERROR_EOF");
    // An incomplete row whose avformat loads must fall through to a subsequent complete row.
    ff::AbiRow partial = sys->abi;
    partial.avutil = 99;
    Ffmpeg fallback;
    std::string fb_why;
    check(load_ffmpeg({partial, sys->abi}, fallback, fb_why) && !fallback.path.empty(),
          "incomplete earlier row falls through to complete row");
    return failures ? 1 : 0;
}
