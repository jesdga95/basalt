// The start's check for the expert profiles the engine ships beside its binary: a missing or empty file, or a missing
// data/profiles folder, gives an error naming the path and the install layout; a pack that names none is never refused.
// Plus the `--gpu-mode split` per-card slice: core::build_expert_rank - the exact code ExpertTier::load_rank calls -
// must split a full profile into contiguous layer ranges that hold the unsliced per-layer rankings, and reject a
// range that reaches outside the profile. ctest passes the repo's data/profiles as the first argument.
#include "basalt/core/shipped_profiles.hpp"
#include "basalt/core/expert_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/// Whether `row` holds every expert of `n_expert` exactly once.
bool is_permutation(const int32_t* row, int n_expert) {
    std::vector<char> seen((size_t) n_expert, 0);
    for (int r = 0; r < n_expert; ++r) {
        const int32_t e = row[r];
        if (e < 0 || e >= n_expert || seen[(size_t) e]) return false;
        seen[(size_t) e] = 1;
    }
    return true;
}

/// The shipped profile `file`, read via core::read_expert_profile (the exact loader ExpertTier::load_rank calls),
/// split at `cut`: each slice's rank table must hold the unsliced profile's rankings of exactly its layers (every
/// expert once per layer), and a slice reaching outside the profile must be refused with an error.
void check_split(const std::string& dir, const std::string& file, int total_layers, int n_expert, int cut) {
    const std::string path = dir + "/" + file;
    std::error_code ec;
    const uint64_t bytes = std::filesystem::file_size(path, ec);
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    std::string rerr;
    if (ec || !basalt::core::read_expert_profile(basalt::core::FileRange{path, 0, bytes}, total_layers, n_expert,
                                                 pairs, slots, rerr)) {
        ++fails;
        std::printf("FAIL %s reads via read_expert_profile (%dx%d): %s\n", file.c_str(), total_layers, n_expert,
                    rerr.c_str());
        return;
    }
    using basalt::core::build_expert_rank;
    std::vector<int32_t> full;
    std::string err;
    check(build_expert_rank(pairs, total_layers, 0, total_layers, n_expert, full, err),
          (file + ": the whole profile builds a rank table").c_str());
    for (int l = 0; l < total_layers; ++l)
        check(is_permutation(full.data() + (size_t) l * n_expert, n_expert),
              (file + ": the whole profile ranks every expert once per layer").c_str());
    const int lo[2] = {0, cut}, n[2] = {cut, total_layers - cut};
    for (int part = 0; part < 2; ++part) {
        std::vector<int32_t> slice;
        std::string serr;
        check(build_expert_rank(pairs, total_layers, lo[part], n[part], n_expert, slice, serr),
              (file + ": the slice [" + std::to_string(lo[part]) + ", " + std::to_string(lo[part] + n[part]) +
               ") builds a rank table").c_str());
        if ((int) slice.size() != n[part] * n_expert) {
            ++fails;
            std::printf("FAIL %s: the slice [%d, %d) has %zu entries, not %d\n", file.c_str(), lo[part],
                        lo[part] + n[part], slice.size(), n[part] * n_expert);
            continue;
        }
        bool same = true;
        for (int l = 0; l < n[part] && same; ++l)
            for (int r = 0; r < n_expert; ++r)
                if (slice[(size_t) l * n_expert + r] != full[(size_t) (lo[part] + l) * n_expert + r]) {
                    same = false;
                    break;
                }
        check(same, (file + ": the slice [" + std::to_string(lo[part]) + ", " + std::to_string(lo[part] + n[part]) +
                     ") holds the unsliced profile's rankings of its layers").c_str());
        for (int l = 0; l < n[part]; ++l)
            check(is_permutation(slice.data() + (size_t) l * n_expert, n_expert),
                  (file + ": the slice ranks every expert once per layer").c_str());
    }
    std::vector<int32_t> bad;
    std::string berr;
    check(!build_expert_rank(pairs, total_layers, -1, total_layers, n_expert, bad, berr) && !berr.empty(),
          (file + ": a slice below the profile's first layer is refused").c_str());
    berr.clear();
    check(!build_expert_rank(pairs, total_layers, cut, total_layers, n_expert, bad, berr) && !berr.empty(),
          (file + ": a slice past the profile's last layer is refused").c_str());
}

/// A non-contiguous slice (a split card whose local layers include the MTP layer last) builds from the same profile:
/// each selected row matches the full profile's ranking of that global layer, and bad layer lists are refused.
void check_layer_ids(const std::string& dir, const std::string& file, int total_layers, int n_expert) {
    const std::string path = dir + "/" + file;
    std::error_code ec;
    const uint64_t bytes = std::filesystem::file_size(path, ec);
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    std::string rerr;
    if (ec || !basalt::core::read_expert_profile(basalt::core::FileRange{path, 0, bytes}, total_layers, n_expert,
                                                 pairs, slots, rerr)) {
        ++fails;
        std::printf("FAIL %s reads via read_expert_profile: %s\n", file.c_str(), rerr.c_str());
        return;
    }
    using basalt::core::build_expert_rank;
    std::vector<int32_t> full;
    std::string err;
    check(build_expert_rank(pairs, total_layers, 0, total_layers, n_expert, full, err), "the whole profile builds for ids");
    const std::vector<int> ids = {0, 1, 2, total_layers - 1};
    std::vector<int32_t> slice;
    check(build_expert_rank(pairs, total_layers, ids, n_expert, slice, err),
          (file + ": a non-contiguous layer list builds a rank table").c_str());
    if ((int) slice.size() == (int) ids.size() * n_expert) {
        bool same = true;
        for (size_t l = 0; l < ids.size() && same; ++l)
            for (int e = 0; e < n_expert; ++e) {
                if (slice[l * (size_t) n_expert + (size_t) e] != full[(size_t) ids[l] * (size_t) n_expert + (size_t) e]) {
                    same = false;
                    break;
                }
            }
        check(same, (file + ": a non-contiguous layer list holds the unsliced rankings of its layers").c_str());
        for (size_t l = 0; l < ids.size(); ++l)
            check(is_permutation(slice.data() + l * (size_t) n_expert, n_expert),
                  (file + ": a non-contiguous slice ranks every expert once per layer").c_str());
    } else {
        ++fails;
        std::printf("FAIL %s: the non-contiguous slice has %zu entries\n", file.c_str(), slice.size());
    }
    std::vector<int32_t> bad;
    std::string berr;
    check(!build_expert_rank(pairs, total_layers, std::vector<int>{-1, 0}, n_expert, bad, berr) && !berr.empty(),
          (file + ": a negative layer id is refused").c_str());
    berr.clear();
    check(!build_expert_rank(pairs, total_layers, std::vector<int>{0, 0}, n_expert, bad, berr) && !berr.empty(),
          (file + ": a repeated layer id is refused").c_str());
    berr.clear();
    check(!build_expert_rank(pairs, total_layers, std::vector<int>{0, total_layers}, n_expert, bad, berr) && !berr.empty(),
          (file + ": a layer id past the profile is refused").c_str());
}
}  // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "basalt_shipped_profiles_test";
    fs::remove_all(root);
    const std::string dir = (root / "data" / "profiles").string();
    using basalt::core::missing_shipped_profile;

    check(missing_shipped_profile(dir, {}).empty(), "a pack that ships no profile is never refused, with or without the folder");
    const std::string no_dir = missing_shipped_profile(dir, {"m-1x2.prof"});
    check(!no_dir.empty(), "no data/profiles folder is refused");
    check(has(no_dir, (dir + "/m-1x2.prof").c_str()), "the error names the missing path");
    check(has(no_dir, "next to bin/"), "the error says data/ must sit next to bin/");

    fs::create_directories(dir);
    { std::ofstream f(dir + "/m-1x2.prof", std::ios::binary); f << "x"; }
    check(missing_shipped_profile(dir, {"m-1x2.prof"}).empty(), "a profile that is there passes");
    const std::string second = missing_shipped_profile(dir, {"m-1x2.prof", "m-1x2-dspark.prof"});
    check(has(second, "m-1x2-dspark.prof"), "the second profile missing is named");
    { std::ofstream f(dir + "/m-1x2-dspark.prof", std::ios::binary); }
    check(has(missing_shipped_profile(dir, {"m-1x2-dspark.prof"}), "m-1x2-dspark.prof"), "an empty profile is refused");

    fs::remove_all(root);

    // the per-card slices of --gpu-mode split, against the profiles the repo ships (ctest names the folder)
    if (argc < 2) {
        ++fails;
        std::printf("FAIL no data/profiles folder given\n");
    } else {
        check_split(argv[1], "hy4flash-42x512.prof", 41, 512, 21);     // 41 MoE layers, no card runs none
        check_split(argv[1], "hy41flash-42x512.prof", 41, 512, 21);
        check_split(argv[1], "deepseek41-40x384.prof", 40, 384, 20);
        check_split(argv[1], "mistral5-72x512.prof", 29, 512, 14);
        check_layer_ids(argv[1], "mistral5-72x512.prof", 29, 512);   // card 0's block layers then the MTP layer
    }
    std::printf(fails == 0 ? "shipped_profiles ok\n" : "shipped_profiles FAILED\n");
    return fails == 0 ? 0 : 1;
}
