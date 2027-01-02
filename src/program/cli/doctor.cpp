// src/program/cli/doctor.cpp - the judgements of `basalt doctor` over what was found (no CUDA, no OS calls), so a CPU
// test can give them any machine. What the machine is asked lives in doctor_run.cpp.
#include "doctor.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

namespace basalt::program::cli {

namespace {

constexpr const char* kDriverUrl = "https://www.nvidia.com/drivers";

std::string cc_text(int major, int minor) { return std::to_string(major) + "." + std::to_string(minor); }

std::string quote(const std::string& in) {
    std::string out = "\"";
    for (const unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else out += (char) c;
        }
    }
    return out + "\"";
}

std::string number_or_null(unsigned long long v) { return v ? std::to_string(v) : "null"; }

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

Finding check_ram(unsigned long long total_mib, unsigned long long available_mib) {
    const std::string total = total_mib ? std::to_string(total_mib / 1024) + " GiB" : std::string("unknown");
    if (available_mib == 0) return {false, "RAM: " + total + " total, the available amount is unknown"};
    const std::string have = "RAM: " + total + " total, " + std::to_string(available_mib / 1024) + " GiB available";
    if (available_mib < kRamWarnMib)
        return {false, have + ": experts that do not fit in VRAM are held in RAM, so close other programs or expect a small model", true};
    return {false, have};
}

Finding check_commit(unsigned long long available_mib, unsigned long long vram_mib) {
    const unsigned long long floor_mib = std::max(kCommitWarnMib, vram_mib + vram_mib / 4);
    const std::string have = "commit charge: " + std::to_string(available_mib / 1024) + " GiB free";
    if (available_mib < floor_mib)
        return {false,
                have + " (RAM plus page file; GPU memory counts too): make the page file larger or close other programs "
                       "if pinned allocations fall back",
                true, "commit"};
    return {false, have, false, "commit"};
}

Finding check_wsl(const std::string& os_name) {
    if (os_name != "WSL2") return {};
    return {false,
            "WSL2 limits CUDA page-locked host memory far below guest RAM: lower --conversation-cache-mib / "
            "--checkpoint-pool-mib or use --vision cpu if pinned allocations fail",
            true, "wsl"};
}

Finding check_kho_cma(unsigned long long cma_bytes, bool unaccounted) {
    if (!unaccounted || cma_bytes < kKhoCmaWarnBytes) return {};
    char gib[32];
    std::snprintf(gib, sizeof gib, "%.1f GiB", (double) cma_bytes / (double) (1ull << 30));
    return {false,
            std::string("unaccounted CMA: ") + gib +
                " of MIGRATE_CMA pageblocks (CmaTotal=0) cannot be page-locked and may shrink pinnable "
                "RAM or disable huge pages; if KHO scratch is enabled, check whether kho=off is appropriate for this host",
            true, "kho_cma"};
}

Finding check_video(const std::string& version, const std::string& path, const std::string& why) {
    if (!version.empty())
        return {false, "video input: " + version + (path.empty() ? "" : " from " + path), false, "video"};
    const std::string reason = why.empty() ? "FFmpeg's libraries did not load" : why;
    return {false,
            "video input is off (" + reason + "): install a shared FFmpeg 6, 7, 8 or 9 build to read video "
            "(docs/platforms.md#ffmpeg-for-video); images and text work without it",
            true, "video"};
}

std::string machine_json(const MachineReport& r) {
    std::string out = "{\"driver\":";
    if (!r.queried) out += "null";
    else {
        out += "{\"name\":" + (r.driver_name.empty() ? std::string("null") : quote(r.driver_name)) + ",\"cuda\":";
        out += r.driver_cuda > 0 ? quote(cc_text(r.driver_cuda / 1000, (r.driver_cuda % 1000) / 10)) : std::string("null");
        out += "}";
    }
    out += ",\"gpus\":";
    if (!r.queried || !r.cards_known) out += "null";
    else {
        out += "[";
        for (size_t i = 0; i < r.cards.size(); ++i) {
            const DoctorCard& c = r.cards[i];
            if (i) out += ",";
            out += "{\"index\":" + (c.number >= 0 ? std::to_string(c.number) : std::string("null"));
            out += ",\"name\":" + (c.name.empty() ? std::string("null") : quote(c.name));
            out += ",\"arch\":" + (c.cc_major > 0 ? quote(cc_text(c.cc_major, c.cc_minor)) : std::string("null"));
            out += ",\"vram_mib\":" + number_or_null(c.vram_mib) + "}";
        }
        out += "]";
    }
    out += ",\"cuda\":{\"cublas\":";
    if (!r.queried) out += "null";
    else if (!r.cublas_loaded) out += "{\"found\":false,\"path\":null,\"version\":null}";
    else out += "{\"found\":true,\"path\":" + (r.cublas_path.empty() ? std::string("null") : quote(r.cublas_path)) +
                ",\"version\":" + quote(r.cublas_version) + "}";
    out += "},\"ram\":{\"total_mib\":" + number_or_null(r.ram_total_mib) +
           ",\"available_mib\":" + number_or_null(r.ram_available_mib) + "},\"checks\":[";
    for (size_t i = 0; i < r.findings.size(); ++i) {
        const Finding& f = r.findings[i];
        if (i) out += ",";
        out += "{\"id\":" + quote(f.id) + ",\"status\":" + (f.problem ? "\"fail\"" : f.warn ? "\"warn\"" : "\"ok\"") +
               ",\"message\":" + quote(f.text) + "}";
    }
    return out + "]}";
}

}  // namespace basalt::program::cli
