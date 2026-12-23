// src/program/bench_nvml.hpp - the NVML reader and the host hardware figures basalt-bench records.
#pragma once

#include "bench_common.hpp"
#include "basalt/core/nvml.hpp"

namespace bench_detail {

// ---------------------------------------------------------------------------------------------- NVML (dlopen)

using Nvml = basalt::core::Nvml;

// ---------------------------------------------------------------------------------------------- hardware

// The host figures a community row records, measured while no engine runs.
struct Hardware {
    std::string cpu;
    double ram_gbps = 0;
    std::vector<std::pair<std::string, double>> h2d;   // PCI bus id as the runtime spells it, GB/s
    std::vector<std::string> integrated;               // normalized PCI bus ids of integrated GPUs

    bool is_integrated(const std::string& bus_id) const {
        const std::string k = basalt::program::normalize_bus_id(bus_id);
        return !k.empty() && std::find(integrated.begin(), integrated.end(), k) != integrated.end();
    }
};

inline double h2d_of(const Hardware& h, const std::string& bus_id) {
    const std::string k = basalt::program::normalize_bus_id(bus_id);
    for (const auto& x : h.h2d)
        if (basalt::program::normalize_bus_id(x.first) == k) return x.second;
    return 0;
}

inline std::string pcie_text(const Nvml::Snap& s) { return s.pcie_gen > 0 && s.pcie_width > 0 ? fmt("%d.0 x%d", s.pcie_gen, s.pcie_width) : ""; }

inline std::string short_card(std::string n) {
    for (const char* v : {"NVIDIA ", "GeForce "})
        if (n.rfind(v, 0) == 0) n.erase(0, std::strlen(v));
    return n;
}

// "hardware" block: one line each for the CPU, the RAM and every GPU in `cards` (bus id, snapshot, h2d).
inline std::string hardware_text(const Hardware& h, const std::vector<std::pair<std::string, Nvml::Snap>>& cards) {
    std::string t = "hardware (measured before the engine starts)\n";
    t += "  CPU   " + (h.cpu.empty() ? std::string("unknown") : h.cpu) + "\n";
    t += h.ram_gbps > 0 ? fmt("  RAM   read %.1f GB/s\n", h.ram_gbps) : std::string("  RAM   read speed not measured\n");
    for (const auto& c : cards) {
        const double g = h2d_of(h, c.first);
        const std::string link = pcie_text(c.second);
        // an integrated GPU has no PCIe link, whatever NVML answers for one
        const bool integrated = c.second.vram_gib <= 0 || h.is_integrated(c.first);
        const std::string where = integrated ? std::string("integrated")
                                             : "PCIe " + (link.empty() ? std::string("unknown") : link);
        t += "  GPU   " + short_card(c.second.name) + "  " + where +
             (g > 0 ? fmt("  host-to-device %.1f GB/s", g) : std::string("  host-to-device not measured")) + "\n";
    }
    return t;
}

}  // namespace bench_detail
