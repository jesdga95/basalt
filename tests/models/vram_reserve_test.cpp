// tests/models/vram_reserve_test.cpp - every model's default --vram-reserve-mib and the docs row that lists them (no GPU).
// argv[1]: docs/configuration/index.md
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using namespace basalt::models;
using basalt::program::resolve_vram_reserve;
using How = basalt::program::VramReserve::How;

int main(int argc, char** argv) {
    int failures = 0;
    auto check = [&](bool ok, const std::string& what) {
        std::printf("%-70s %s\n", what.c_str(), ok ? "ok" : "FAIL");
        failures += !ok;
    };
    constexpr int kFloor = 128;   // the platform floor on Linux
    // what each model resolves an unset value to, one card
    struct Want { const VramReserveDefault* d; int mib; int split; };
    const Want want[] = {{&kQwen4expReserve, 700, 700}, {&kQwen4A3bReserve, 544, 544}, {&kGemma4Reserve, 1024, 1024}, {&kInkling2Reserve, 1024, 1024},
                         {&kHy4flashReserve, 1536, 512}, {&kGlm5nextReserve, 0, 0}, {&kNemotronhReserve, 3072, 3072}, {&kDeepseek41Reserve, 0, 0},
                         {&kErnie55Reserve, 0, 0}, {&kMistral5Reserve, 512, 512}, {&kQwen35Reserve, 0, 0}};
    for (const Want& w : want) {
        const std::string n = w.d->arch;
        check(default_vram_reserve_mib(*w.d, 1) == w.mib, n + ": unset, one card: " + std::to_string(w.mib));
        check(default_vram_reserve_mib(*w.d, 2) == w.split, n + ": unset, split: " + std::to_string(w.split));
        check(resolve_vram_reserve(false, 0, w.mib, 0).mib == w.mib && resolve_vram_reserve(false, 0, w.mib, 0).how == How::Default,
              n + ": unset resolves to the default");
        check(resolve_vram_reserve(true, 333, w.mib, 0).mib == 333, n + ": a value given is kept");
    }
    // the floors on top of the defaults
    check(resolve_vram_reserve(false, 0, kQwen4expReserve.mib, kFloor).mib == 700, "qwen4exp: the default clears the platform floor");
    check(resolve_vram_reserve(true, 64, kQwen4expReserve.mib, kFloor).mib == kFloor, "qwen4exp: a value under the floor is raised");
    check(resolve_vram_reserve(false, 0, kGlm5nextReserve.mib, 512 + 900).mib == 512 + 900, "glm5next: unset takes its floor, 512 + the pass");
    check(resolve_vram_reserve(true, 0, kGlm5nextReserve.mib, 512 + 900).how == How::Raised, "glm5next: a given 0 is raised to its floor");
    check(kQwen4expSmallCardReserveMib == 300 && kQwen4expSmallCardReserveMib < kQwen4expReserve.mib, "qwen4exp: small-card reserve 300");
    check(resolve_vram_reserve(false, 0, kQwen4A3bReserve.mib, kFloor).mib == 544, "qwen4exp-a3b: the default clears the platform floor");
    check(resolve_vram_reserve(false, 0, kQwen4A3bReserve.mib, 256).mib == 544, "qwen4exp-a3b: and the paging drivers' floor");
    check(kQwen4expSmallCardReserveMib < kQwen4A3bReserve.mib, "qwen4exp-a3b: the small-card reserve is below it");
    for (const VramReserveDefault* d : kVramReserveDefaults)
        check(d->covers && *d->covers, std::string(d->arch) + ": says what its reserve covers");

    // the docs row lists the same values
    if (argc < 2) { std::printf("no docs path\n"); return 1; }
    std::ifstream f(argv[1]);
    std::string line, row;
    while (std::getline(f, line))
        if (line.rfind("| `vram-reserve-mib` |", 0) == 0) row = line;
    check(!row.empty(), "docs: the vram-reserve-mib row exists");
    const std::string head = "unset: each model's own spare (";
    const size_t a = row.find(head);
    const size_t b = a == std::string::npos ? a : row.find(") |", a);
    check(a != std::string::npos && b != std::string::npos, "docs: the unset cell is there");
    if (a != std::string::npos && b != std::string::npos) {
        const std::string cell = row.substr(a + head.size(), b - a - head.size());
        std::string expect, last;
        for (const VramReserveDefault* d : kVramReserveDefaults) {
            const std::string t = d->docs;
            check(t.empty() == (d->mib == 0 && d->split_card_mib == 0), std::string(d->arch) + ": a listed default is one above 0");
            if (t.empty() || t == last) continue;
            expect += (expect.empty() ? "" : "; ") + t;
            last = t;
        }
        check(cell == expect, "docs: the cell is the table's entries");
        if (cell != expect) std::printf("  docs:  %s\n  table: %s\n", cell.c_str(), expect.c_str());
        check(kQwen4expReserve.mib == 700 && std::string(kQwen4expReserve.docs).find("700") != std::string::npos &&
              std::string(kQwen4expReserve.docs).find(std::to_string(kQwen4expSmallCardReserveMib)) != std::string::npos,
              "docs: Flash-Next's 700 and 300 are the table's");
        check(std::string(kQwen4A3bReserve.docs).find(std::to_string(kQwen4A3bReserve.mib)) != std::string::npos &&
              std::string(kQwen4A3bReserve.docs).find(std::to_string(kQwen4expReserve.mib)) != std::string::npos,
              "docs: Qwen4-35B-A3B's 544 and the paging drivers' 700 are the table's");
        check(std::string(kHy4flashReserve.docs).find(std::to_string(kHy4flashReserve.mib)) != std::string::npos &&
              std::string(kHy4flashReserve.docs).find(std::to_string(kHy4flashReserve.split_card_mib)) != std::string::npos,
              "docs: Hy4-flash's one-card and split values are the table's");
        check(kGemma4Reserve.mib == 1024 && std::string(kGemma4Reserve.docs).find("1 GiB") != std::string::npos,
              "docs: Gemma 4 and Inkling's 1 GiB is the table's");
    }
    return failures ? 1 : 0;
}
