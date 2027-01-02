// tests/program/doctor_test.cpp - what `basalt doctor` says about a machine it is handed (no GPU, no driver needed).
#include "doctor.hpp"

#include <cstdio>
#include <string>

using namespace basalt::program::cli;

namespace {
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }
}  // namespace

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-70s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };

    {
        const Finding f = check_driver(0, "", 13);
        check(f.problem && has(f.text, "no NVIDIA driver") && has(f.text, "nvidia.com/drivers"), "no driver: a problem with the fix");
    }
    {
        const Finding f = check_driver(12080, "570.86.10", 13);
        check(f.problem && has(f.text, "570.86.10") && has(f.text, "CUDA 12.8") && has(f.text, "580 or newer"),
              "a CUDA 12.8 driver: too old, named with its version and the fix");
    }
    {
        const Finding f = check_driver(13030, "610.57.04", 13);
        check(!f.problem && has(f.text, "610.57.04") && has(f.text, "CUDA 13.3"), "a CUDA 13.3 driver: passes, named");
    }
    check(!check_driver(13000, "", 13).problem, "CUDA 13.0 exactly: passes");

    const DoctorCard b5090{0, "RTX 5090", 12, 0}, b4090{1, "RTX 4090", 8, 9}, spark{0, "GB10", 12, 1};
    {
        const Finding f = check_gpus({b5090, b4090}, true, 120);
        check(!f.problem && has(f.text, "GPU 0 RTX 5090 (12.0)") && has(f.text, "GPU 1 RTX 4090 (8.9)"),
              "a 12.0 card among others: passes, every card listed");
    }
    {
        const Finding f = check_gpus({b4090}, true, 120);
        check(f.problem && has(f.text, "compute capability 12.0") && has(f.text, "found GPU 1 RTX 4090 (8.9)"),
              "an Ada card alone: a problem naming what was found");
    }
    check(check_gpus({b5090}, true, 121).problem, "a 12.1 build refuses a 12.0 card");
    check(!check_gpus({spark}, true, 121).problem, "a 12.1 build takes the GB10");
    {
        const Finding f = check_gpus({}, true, 120);
        check(f.problem && has(f.text, "no GPU is visible"), "no card visible: a problem");
    }
    {
        const Finding f = check_gpus({}, false, 120);
        check(f.problem && has(f.text, "NVML"), "cards not listable: a problem naming the management library");
    }
    {
        const Finding f = check_gpus({DoctorCard{3, "", 0, 0}}, true, 120);
        check(f.problem && has(f.text, "compute capability unknown"), "a card of unknown capability is not taken");
    }

    {
        const Finding f = check_wsl("WSL2");
        check(!f.problem && f.warn && f.id == "wsl" && !f.text.empty(), "WSL2: a warning named wsl");
        check(check_wsl("Linux").text.empty() && check_wsl("Windows").text.empty(), "Linux and Windows: no line");
    }
    {
        check(check_kho_cma(0, 0).text.empty(), "no CMA: no line");
        check(check_kho_cma(0, 200).text.empty(), "small unaccounted CMA (< 256 MiB): no line");
        check(check_kho_cma(0, 255).text.empty(), "unaccounted CMA one MiB below the threshold: no line");
        check(check_kho_cma(4096, 2048).text.empty(), "explicit CmaTotal > 0: no KHO warning");
        const Finding at = check_kho_cma(0, 256);
        check(!at.problem && at.warn && at.id == "cma" && has(at.text, "kho=off"),
              "unaccounted CMA at the exact 256 MiB threshold: warning naming kho=off");
        const Finding f = check_kho_cma(0, 6144);
        check(!f.problem && f.warn && f.id == "cma" && has(f.text, "6.0 GiB") && has(f.text, "CmaTotal 0") &&
                  has(f.text, "if KHO scratch is enabled") && has(f.text, "kho=off"),
              "unaccounted CMA >= 256 MiB with CmaTotal 0: warning with conditional kho=off advice");
    }
    {
        const Finding f = check_video("FFmpeg 8 (libavformat 62.3.100)", "/usr/lib/libavformat.so.62", "");
        check(!f.problem && !f.warn && f.id == "video" && has(f.text, "FFmpeg 8") &&
              has(f.text, "from /usr/lib/libavformat.so.62"), "video loaded: passes, names the release and the library");
        const Finding no_path = check_video("FFmpeg 8 (libavformat 62.3.100)", "", "");
        check(!no_path.problem && !no_path.warn && !has(no_path.text, " from "), "video loaded without a path: passes");
        const Finding off = check_video("", "", "no FFmpeg libraries found (tried libavformat.so.62)");
        check(!off.problem && off.warn && off.id == "video" && has(off.text, "video input is off") &&
              has(off.text, "libavformat.so.62") && has(off.text, "shared FFmpeg 6, 7, 8 or 9 build") &&
              has(off.text, "docs/platforms.md#ffmpeg-for-video"), "video off: a warning with the reason and the fix");
        const Finding blank = check_video("", "", "");
        check(!blank.problem && blank.warn && has(blank.text, "did not load"), "video off with no reason: still a warning");
    }
    {
        const Finding f = check_ram(65536, 4096);
        check(!f.problem && f.warn && has(f.text, "64 GiB total") && has(f.text, "4 GiB available"), "low available RAM: a warning");
        check(!check_ram(65536, 40000).warn, "plenty of RAM: no warning");
        check(!check_ram(65536, 0).warn && has(check_ram(65536, 0).text, "unknown"), "RAM unreadable: no warning, says unknown");
    }
    {
        const Finding low = check_commit(10240, 16384);
        check(!low.problem && low.warn && low.id == "commit" && has(low.text, "10 GiB free") &&
                  has(low.text, "page file"),
              "low commit charge: a warning naming the page file");
        const Finding tight_for_vram = check_commit(24576, 32768);
        check(!tight_for_vram.problem && tight_for_vram.warn && tight_for_vram.id == "commit",
              "commit charge below 1.25x VRAM: a warning");
        const Finding ok = check_commit(65536, 32768);
        check(!ok.problem && !ok.warn && ok.id == "commit" && has(ok.text, "64 GiB free"),
              "plenty of commit charge: no warning");
    }
    {
        MachineReport r;
        r.driver_cuda = 13030;
        r.driver_name = "610.57.04";
        r.cards_known = true;
        r.cards = {{0, "RTX \"5090\"", 12, 0, 32607}, {1, "", 0, 0}};
        r.cublas_loaded = true;
        r.cublas_path = "C:\\cuda\\cublas64_13.dll";
        r.cublas_version = "13.0.2";
        r.ram_total_mib = 65536;
        r.findings = {check_driver(13030, "610.57.04", 13), check_ram(65536, 1024)};
        r.findings[0].id = "driver";
        r.findings[1].id = "ram";
        const std::string j = machine_json(r);
        check(has(j, "\"driver\":{\"name\":\"610.57.04\",\"cuda\":\"13.3\"}"), "json: the driver");
        check(has(j, "{\"index\":0,\"name\":\"RTX \\\"5090\\\"\",\"arch\":\"12.0\",\"vram_mib\":32607}"), "json: a card, quoted");
        check(has(j, "{\"index\":1,\"name\":null,\"arch\":null,\"vram_mib\":null}"), "json: an unknown card is nulls");
        check(has(j, "\"path\":\"C:\\\\cuda\\\\cublas64_13.dll\",\"version\":\"13.0.2\""), "json: cuBLAS with an escaped path");
        check(has(j, "\"ram\":{\"total_mib\":65536,\"available_mib\":null}"), "json: RAM, unknown as null");
        check(has(j, "{\"id\":\"driver\",\"status\":\"ok\"") && has(j, "{\"id\":\"ram\",\"status\":\"warn\""), "json: statuses");
        MachineReport none;
        none.queried = false;
        const std::string m = machine_json(none);
        check(has(m, "\"driver\":null,\"gpus\":null") && has(m, "\"cublas\":null"), "json: a machine not queried is nulls");
        MachineReport no_video;
        no_video.findings = {check_video("", "", "no FFmpeg libraries found")};
        check(has(machine_json(no_video), "{\"id\":\"video\",\"status\":\"warn\""), "json: video off is a warn check");
        MachineReport kho_cma;
        kho_cma.findings = {check_kho_cma(0, 6144)};
        check(has(machine_json(kho_cma), "{\"id\":\"cma\",\"status\":\"warn\"") &&
                  has(machine_json(kho_cma), "kho=off"),
              "json: unaccounted CMA is a warn check");
    }
    return failures != 0;
}
