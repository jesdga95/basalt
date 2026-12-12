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
    return failures != 0;
}
