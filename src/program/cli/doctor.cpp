// src/program/cli/doctor.cpp - the judgements of `basalt doctor` over what was found (no CUDA, no OS calls), so a CPU
// test can give them any machine. What the machine is asked lives in doctor_run.cpp.
#include "doctor.hpp"

#include <string>

namespace basalt::program::cli {

namespace {

constexpr const char* kDriverUrl = "https://www.nvidia.com/drivers";

std::string cc_text(int major, int minor) { return std::to_string(major) + "." + std::to_string(minor); }

}  // namespace

Finding check_driver(int driver_cuda, const std::string& driver_name, int need_major) {
    const std::string named = driver_name.empty() ? std::string() : " " + driver_name;
    if (driver_cuda <= 0)
        return {true, "no NVIDIA driver was found: install the NVIDIA driver, release 580 or newer, from " +
                          std::string(kDriverUrl)};
    const int major = driver_cuda / 1000, minor = (driver_cuda % 1000) / 10;
    const std::string have = "the NVIDIA driver" + named + " (CUDA " + std::to_string(major) + "." + std::to_string(minor) + ")";
    if (major < need_major)
        return {true, have + " is older than Basalt needs (CUDA " + std::to_string(need_major) +
                          "): install release 580 or newer from " + kDriverUrl};
    return {false, have};
}

Finding check_gpus(const std::vector<DoctorCard>& cards, bool known, int build_cc) {
    const std::string need = cc_text(build_cc / 10, build_cc % 10);
    if (!known)
        return {true, "the NVIDIA management library (NVML) did not load, so the GPUs cannot be listed: reinstall the "
                      "NVIDIA driver from " + std::string(kDriverUrl)};
    std::string found;
    bool usable = false;
    for (const DoctorCard& c : cards) {
        const bool cc_known = c.cc_major > 0;
        if (cc_known && c.cc_major * 10 + c.cc_minor == build_cc) usable = true;
        if (!found.empty()) found += ", ";
        found += "GPU " + (c.number >= 0 ? std::to_string(c.number) : std::string("?")) + " " +
                 (c.name.empty() ? std::string("(unnamed)") : c.name) + " (" +
                 (cc_known ? cc_text(c.cc_major, c.cc_minor) : std::string("compute capability unknown")) + ")";
    }
    if (cards.empty())
        return {true, "no GPU is visible (CUDA_VISIBLE_DEVICES may hide them): Basalt needs a Blackwell GPU of compute "
                      "capability " + need};
    if (!usable)
        return {true, "no Blackwell GPU of compute capability " + need + " is visible (found " + found +
                          "): this build runs on " + (build_cc == 121 ? "the integrated GPU of a DGX Spark or RTX Spark"
                                                                       : "an RTX 50-series or RTX PRO Blackwell card")};
    return {false, found};
}

}  // namespace basalt::program::cli
