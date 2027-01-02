// tests/program/engine_session_test.cpp - Engine::start against a stand-in engine (this binary run with --serve): an
// error-marked log line during a healthy start does not fail it, an engine that exits before READY does, with its
// error lines in the reason; an engine with lossy flags reports them. Also the default engine and fixtures paths and
// the community refusal of engine flags. CPU only.
#include "basalt/program/engine_session.hpp"

#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("engine_session %-58s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

// The stand-in: `--serve ok` logs a warning and an error line, then serves; `--serve die` logs an error line and exits;
// `--serve lossy` starts as an engine with --route-tail-skip 7 does. `--serve continuous` serves requests in slot 0.
int stand_in(const std::string& mode) {
    if (mode == "continuous" || mode == "windows") {
        std::printf("INFO batch_slots=1 continuous=1\nREADY 4096 stop\n");
        std::fflush(stdout);
        int run = 0;
        for (std::string line; std::getline(std::cin, line);) {
            if (line == "QUIT") break;
            if (line.rfind("BGEN 0 ", 0) != 0) return 1;
            const std::string ids = line.substr(line.find_last_of(' ') + 1);
            const int n = 1 + (int) std::count(ids.begin(), ids.end(), ',');
            const int reused = run == 1 || n < 3 ? 0 : 2;
            std::printf("PP %d %d 2 %d\nT 7\nDONE 1 %d 2.0 1.0 length 0 0 %d 4 5 0 0 0.0 %d 1 1\n",
                        n, n, (n - reused) * 500, n, reused, n - reused);
            // A missed CRLF terminator must fail the test instead of waiting for a BDONE that never comes.
            if (++run == 3) std::printf("BADM 0 0\r\nERR read past BADM\n");
            else if (line.rfind("BGEN 0 1 ", 0) == 0) std::printf("BADM 0 0\n");
            else if (mode == "windows") {
                // Nine logged windows, including the suffix. EOS cuts the final emission short.
                std::printf("BADM 0 1\nBT 0 8 9 10 11 12 13 14 15\nBDONE 0 9 stop 20.0 1 170 9\n");
            } else std::printf("BADM 0 1\nBT 0 8\nBT 0 9\nBDONE 0 3 stop 20.0 0 2 2%s\n", run == 1 ? " 27 30 4" : "");
            std::fflush(stdout);
        }
        return 0;
    }
    if (mode == "silent") return 42;
    if (mode == "missing-dll") basalt::platform::hard_exit(static_cast<int>(0xC0000135u));
    if (mode.rfind("batch-", 0) == 0) {
        std::printf("INFO batch_slots=3\nREADY 4096 stop\n");
        std::fflush(stdout);
        if (mode == "batch-exit") {
            std::fprintf(stderr, "engine error: scripted early exit\n");
            return 1;
        }
        std::string line;
        if (!std::getline(std::cin, line)) return 1;
        if (mode == "batch-good") {
            std::printf("T 11\nDONE 1 2 10 3 length 2 4 1 5 8 0 0 0 2\nBADM 0 1\n");
            if (!std::getline(std::cin, line)) return 1;
            std::printf("BT 0 12 13\nDONE 0 2 20 0 length 0 0 0 0 0 0 0 0 2\nBADM 1 2\n");
            if (!std::getline(std::cin, line)) return 1;
            std::printf("BT 1 21\nT 31\nDONE 1 2 30 7 stop 1 2 0 0 0 0 0 0 2\nBADM 2 0\n");
            std::printf("BT 0 14\nBDONE 0 4 length 17 3 6 2 7 10 0\n");
            std::printf("BT 1 22 23\nBDONE 1 3 stop 19 4 8 2 9 12 0\n");
        } else if (mode == "batch-empty") {
            std::printf("DONE 0 2 10 0 length 0 0 0 0 0 0 0 0 2\nBADM 0 0\n");
        } else if (mode == "batch-empty-window") {
            std::printf("DONE 0 2 10 0 length 0 0 0 0 0 0 0 0 2\nBADM 0 2\n");
            std::printf("BDONE 0 0 stop 4 0 0 1\n");
        } else if (mode.rfind("batch-admit-", 0) == 0) {
            std::printf("T 11\nDONE 1 2 10 3 %s 0 0 0 0 0 0 0 0 2\nBADM 0 0\n",
                        mode.substr(12).c_str());
        } else {
            std::printf("T 11\nDONE 1 2 10 3 length 0 0 0 0 0 0 0 0 2\nBADM 0 1\n");
            std::printf("BDONE 0 1 %s 4 0 0 1\n", mode.substr(6).c_str());
        }
        std::fflush(stdout);
        while (std::getline(std::cin, line)) if (line == "QUIT") break;
        return 0;
    }
    if (mode == "lossy") {
        std::fprintf(stderr, "basalt: warning: lossy flags enabled, these flags will affect the accuracy of the served model\n");
        std::fprintf(stderr, "basalt: warning: --route-tail-skip 7 drops low-ranked missed experts\n");
        std::fflush(stderr);
        std::printf("INFO batch_slots=1\nINFO lossy=--route-tail-skip\nREADY 4096 stop\n");
        std::fflush(stdout);
        for (std::string line; std::getline(std::cin, line);)
            if (line.rfind("QUIT", 0) == 0) break;
        return 0;
    }
    std::fprintf(stderr, "basalt serve: warning: a copy was skipped\n");
    std::fprintf(stderr, "basalt serve: error: a swap failed (layer 3)\n");
    std::fflush(stderr);
    if (mode == "die") return 1;
    std::printf("INFO batch_slots=1\nREADY 4096 stop\n");
    std::fflush(stdout);
    for (std::string line; std::getline(std::cin, line);)
        if (line.rfind("QUIT", 0) == 0) break;
    return 0;
}

std::string read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--serve") == 0) {
        // Replay one request's draft log for the bench's per-width report.
        if (argc >= 4 && std::strcmp(argv[2], "windows") == 0) {
            for (int i = 4; i + 1 < argc; ++i)
                if (std::strcmp(argv[i], "--draft-log") == 0) std::filesystem::copy_file(argv[3], argv[i + 1]);
            return stand_in("windows");
        }
        return stand_in(argv[2]);
    }
    // Match basalt-bench when the batch-exit child closes stdin during a write.
    basalt::platform::ignore_broken_pipe();
    check(basalt::program::fixture_vocab_refusal(120831, 120832, "d").empty(), "fixtures inside the vocabulary run");
    check(basalt::program::fixture_vocab_refusal(248069, 0, "d").empty(), "an unknown vocabulary refuses nothing");
    check(basalt::program::fixture_vocab_refusal(248069, 120832, "d").find("token id 248069, past this model's vocabulary of 120832") != std::string::npos,
          "fixtures of another tokenizer are refused by id and vocabulary");
    {
        const std::string answer = "{\"arch\":\"x\",\"kv\":{\"supported\":[\"fp16\",\"int8\"],\"default\":\"fp16\",\"experimental\":[]},\"spec\":0}";
        check(basalt::program::plan_takes_kv(answer, "int8") && basalt::program::plan_takes_kv(answer, "fp16"), "a plan's kv list takes its formats");
        check(!basalt::program::plan_takes_kv(answer, "k8v5") && !basalt::program::plan_takes_kv("{\"arch\":\"x\"}", "int8"),
              "a format outside the list, and a plan without one, are not taken");
        const auto community = [](const char* named, const char* experimental) {
            return basalt::program::plan_community_kv(std::string("{\"arch\":\"x\",\"community_kv\":\"") + named +
                                                      "\",\"kv\":{\"supported\":[\"fp16\",\"fp8\",\"int8\"],\"default\":\"fp16\",\"experimental\":[" +
                                                      experimental + "]},\"spec\":0}");
        };
        check(community("", "") == "int8" && community("", "\"k8v5\"") == "int8", "a community run takes int8 where the model offers it");
        check(community("", "\"int8\",\"nvfp4\"").empty(), "an experimental int8 leaves the model's default");
        check(community("int8", "\"int8\"") == "int8" && community("fp8", "\"int8\"") == "fp8", "the registry's format is taken over an experimental int8");
        check(community("k8v4", "\"int8\"").empty() && basalt::program::plan_community_kv("{\"arch\":\"x\"}").empty(),
              "a format the model does not take, and a plan without a list, pass none");
    }

    {
        using basalt::program::parse_depth;
        long long n = 0;
        check(parse_depth("9223372036854775807", n) && n == 9223372036854775807LL, "largest integer depth");
        check(parse_depth("1.5K", n) && n == 1536, "fractional depth");
        check(parse_depth("262k", n) && n == 262144, "rounded context depth");
        check(parse_depth("0.0009765625k", n) && n == 1, "one token in k");
        check(parse_depth("9007199254740991k", n) && n == 9223372036854774784LL, "largest whole k depth");
        for (const char* s : {"9223372036854775808", "9007199254740992k", "0.0001K", "infk", "nank", "16x"})
            check(!parse_depth(s, n), "invalid depth", s);
    }
    {
        std::vector<std::string> args = {"--kv", "fp16", "--adapter", "a.gguf"};
        basalt::program::merge_args(args, {"--kv", "int8", "--adapter", "b.gguf,name=b", "--adapter", "c.gguf,name=c"});
        check(args == std::vector<std::string>{"--kv", "int8", "--adapter", "a.gguf", "--adapter", "b.gguf,name=b", "--adapter", "c.gguf,name=c"},
              "a flag takes its new value, every adapter is kept");
    }
    const std::string self = std::filesystem::absolute(argv[0]).string();
    const std::string dir = std::filesystem::temp_directory_path().string();
    {
        const std::string path = dir + "/engine_session_test.ids";
        std::vector<std::vector<int64_t>> lines;
        std::string err;
        std::ofstream(path) << "0,\t2147483647\r\n\n 1 2\n";
        check(basalt::program::read_id_lines(path, lines, err) && lines == std::vector<std::vector<int64_t>>{{0, 2147483647}, {1, 2}},
              "fixture ids keep their lines and separators", err);
        const std::string invalid[] = {"-1", "+2", "1-2", "1+2", "2147483648", "9223372036854775808", "1,2x", std::string("1\0,2", 4)};
        for (const auto& s : invalid) {
            std::ofstream(path) << s;
            check(!basalt::program::read_id_lines(path, lines, err), "invalid fixture id", s);
        }
        std::filesystem::remove(path);
    }
    {
        const std::string log = dir + "/engine_session_test_ok.log";
        basalt::program::Engine e;
        std::string err;
        const bool up = e.start(self, {"ok"}, log, err);
        check(up, "an error line in a healthy start does not fail it", err);
        check(e.info["batch_slots"] == "1", "the INFO line is read", e.info["batch_slots"]);
        check(e.info.count("lossy") == 0, "a start without lossy flags reports none");
        e.stop();
        check(read_all(log).find("error: a swap failed") != std::string::npos, "the error line is in the log");
        std::filesystem::remove(log);
    }
    {
        const std::string log = dir + "/engine_session_test_die.log";
        basalt::program::Engine e;
        std::string err;
        const bool up = e.start(self, {"die"}, log, err);
        check(!up, "an engine that exits before READY fails the start");
        check(err.find("the engine exited before READY") == 0, "the reason says so", err);
        check(err.find("error: a swap failed (layer 3)") != std::string::npos, "the reason carries the error line", err);
        check(err.find("warning:") == std::string::npos, "the reason leaves the warning out", err);
        std::filesystem::remove(log);
    }
    {
        const std::string log = dir + "/engine_session_test_silent.log";
        basalt::program::Engine e;
        std::string err;
        check(!e.start(self, {"silent"}, log, err), "a silent exit before READY fails the start");
        check(read_all(log).empty(), "the silent exit leaves no engine log");
        check(err.find("exit status 42") != std::string::npos, "the silent exit reports the child status", err);
        std::filesystem::remove(log);
    }
    if (basalt::platform::host_os_name() == "Windows") {
        const std::string log = dir + "/engine_session_test_missing_dll.log";
        basalt::program::Engine e;
        std::string err;
        check(!e.start(self, {"missing-dll"}, log, err), "a missing DLL status before READY fails the start");
        check(read_all(log).empty(), "the missing DLL status leaves no engine log");
        check(err.find("0xC0000135") != std::string::npos, "the full loader status reaches the parent", err);
        check(err.find("required DLL") != std::string::npos, "the reason points to the missing runtime dependency", err);
        std::filesystem::remove(log);
    }
    {
        const std::string log = dir + "/engine_session_test_lossy.log";
        basalt::program::Engine e;
        std::string err;
        const bool up = e.start(self, {"lossy"}, log, err);
        check(up, "a start with lossy flags is a start", err);
        check(e.info["lossy"] == "--route-tail-skip", "the lossy flags are read from INFO", e.info["lossy"]);
        e.stop();
        std::filesystem::remove(log);
    }
    {
        const std::string log = dir + "/engine_session_test_continuous.log";
        basalt::program::Engine e;
        basalt::program::Done d;
        std::string err;
        const bool up = e.start(self, {"continuous"}, log, err);
        check(up, "a continuous engine starts", err);
        if (up) {
            check(e.request("", 8, {1, 2, 3}, d) && d.hits == 27 && d.lookups == 30,
                  "BDONE gives the slot's expert counts", d.err);
            check(d.reused == 2 && d.read_n == 1, "a continuing slot keeps the prompt counts from DONE");
            check(d.complete_window_log(2) && !d.complete_window_log(1) && !d.complete_window_log(3),
                  "BDONE counts the admission window once and rejects partial or duplicated logs");
            check(e.request("", 8, {1, 2, 3}, d) && d.hits == 0 && d.lookups == 0,
                  "a short BDONE carries no expert counts", d.err);
            check(d.reused == 0 && d.read_n == 3, "a fresh prompt resets reuse");
            check(e.request("", 1, {1, 2, 3}, d) && d.hits == 4 && d.lookups == 5,
                  "CRLF admission end keeps DONE's expert counts", d.err);
            check(d.reused == 2 && d.read_n == 1, "a slot ending at admission keeps the prompt counts from DONE");
            check(d.complete_window_log(1) && !d.complete_window_log(0) && !d.complete_window_log(2),
                  "a slot ending at admission uses the window count from DONE");
            check(basalt::program::Done{}.complete_window_log(2), "older engines allow nonempty draft logs");
        }
        e.stop();
        std::filesystem::remove(log);
    }
    {
        const std::string log = dir + "/engine_session_test_batch.log";
        basalt::program::Engine e;
        std::string err;
        std::vector<basalt::program::SlotResult> slots;
        const bool up = e.start(self, {"batch-good"}, log, err);
        check(up, "scripted batch engine starts", err);
        if (up) {
            const bool ok = e.batch_request("", 8, {{1, 2}, {3, 4}, {5, 6}}, slots, err);
            check(ok, "interleaved batch admissions and windows complete", err);
            if (ok && slots.size() == 3) {
                const auto& a = slots[0].d;
                const auto& b = slots[1].d;
                const auto& c = slots[2].d;
                check(a.generated == 4 && b.generated == 3 && c.generated == 1,
                      "BADM 1, 2 and 0 preserve cumulative token counts");
                check(a.decode_ms == 20 && a.accepted == 5 && a.offered == 10,
                      "admission and window decode time and draft counts accumulate");
                check(b.decode_ms == 19 && b.accepted == 4 && b.offered == 8 &&
                      c.decode_ms == 7 && c.accepted == 1 && c.offered == 2,
                      "window-only and admission-only timing and counters survive");
                check(a.prompt_ms == 10 && a.reused == 1 && a.read_n == 2 &&
                      slots[0].windows == 2 && slots[1].windows == 2,
                      "prompt statistics and window counts survive interleaving");
                check(slots[0].bursts.size() == 3 && slots[1].bursts.size() == 2 &&
                      slots[2].bursts.size() == 1 && b.first_token_s >= 0 &&
                      a.wall_s >= a.first_token_s && b.wall_s >= b.first_token_s,
                      "bursts and per-client timing include delayed first tokens");
            } else {
                check(false, "batch returns three slot results");
            }
        }
        e.stop();
        std::filesystem::remove(log);
    }
    for (const std::string mode : {"batch-admit-room", "batch-admit-error", "batch-admit-cancel",
                                   "batch-room", "batch-error", "batch-cancel", "batch-empty",
                                   "batch-empty-window", "batch-exit"}) {
        const std::string log = dir + "/engine_session_test_" + mode + ".log";
        basalt::program::Engine e;
        std::string err;
        std::vector<basalt::program::SlotResult> slots;
        const bool up = e.start(self, {mode}, log, err);
        check(up, mode + " engine starts", err);
        if (up) {
            std::vector<int64_t> prompt(mode == "batch-exit" ? 1000000 : 2, 12345);
            const bool ok = e.batch_request("", 8, {prompt}, slots, err);
            check(!ok, mode + " rejects failed or empty completion", err);
            check(!err.empty(), mode + " reports the failure");
        }
        e.stop();
        std::filesystem::remove(log);
    }
    {   // the engine and fixtures a program uses without --engine / --fixtures
        namespace fs = std::filesystem;
        const fs::path top = fs::path(dir) / "engine_session_test_install";
        fs::remove_all(top);
        fs::create_directories(top / "bin");
        const std::string bench = (top / "bin" / "basalt-bench.exe").string(), built = "/build/bin/basalt";
        check(basalt::program::default_engine(bench, built) == built, "no engine beside the program: the build's");
        std::ofstream((top / "bin" / "basalt.exe").string()) << "x";
        fs::permissions(top / "bin" / "basalt.exe", fs::perms::owner_all);
        const std::string got = basalt::program::default_engine(bench, built);
        check(got == (top / "bin" / "basalt.exe").string(), "the engine beside the program, with its suffix", got);
        check(basalt::program::default_engine("", built) == built, "a program that cannot name itself: the build's");
        // the same rule for another program beside it: basalt-bench finds basalt-device for its hardware measurements
        const std::string dev_built = "/build/bin/basalt-device";
        check(basalt::program::default_beside(bench, "basalt-device", dev_built) == dev_built,
              "no device beside the program: the build's");
        std::ofstream((top / "bin" / "basalt-device.exe").string()) << "x";
        fs::permissions(top / "bin" / "basalt-device.exe", fs::perms::owner_all);
        const std::string dev_got = basalt::program::default_beside(bench, "basalt-device", dev_built);
        check(dev_got == (top / "bin" / "basalt-device.exe").string(), "the device beside the program, with its suffix", dev_got);
        check(basalt::program::default_beside("", "basalt-device", dev_built) == dev_built,
              "a program that cannot name itself: the build's device");
        check(basalt::program::default_fixtures(top.string(), "/build/data/bench") == "/build/data/bench",
              "no data/bench in the install: the build's fixtures");
        fs::create_directories(top / "data" / "bench");
        check(basalt::program::default_fixtures(top.string(), "/build/data/bench") == (top / "data" / "bench").string(),
              "the install's data/bench");
        fs::remove_all(top);
    }
    {   // --community and engine flags: the engine's plan names the lossy ones
        using basalt::program::community_refusal;
        const std::string plan = "{\"arch\":\"qwen4exp\",\"lossy\":\"--route-tail-skip\",\"spec\":8}";
        std::string got = community_refusal({"--route-tail-skip", "7"}, plan);
        check(got == "--community runs the model as it is: --route-tail-skip is a lossy flag", "a lossy flag is named as one", got);
        got = community_refusal({"--route-prior", "--route-tail-skip"}, "{\"lossy\":\"--route-prior,--route-tail-skip\"}");
        check(got == "--community runs the model as it is: --route-prior, --route-tail-skip are lossy flags", "and every one", got);
        got = community_refusal({"--kv", "fp16"}, "{\"arch\":\"qwen4exp\",\"lossy\":\"\",\"spec\":8}");
        check(got == "--community runs the fixed preset: --kv would make the row incomparable", "another flag is still refused", got);
        got = community_refusal({"--route-tail-skip", "7"}, "");
        check(got == "--community runs the fixed preset: --route-tail-skip would make the row incomparable",
              "an engine that cannot plan (a model without the flag) still refuses it", got);
    }
    return failures ? 1 : 0;
}
