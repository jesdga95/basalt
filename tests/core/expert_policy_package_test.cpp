#include "basalt/core/expert_policy_package.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void text(const std::string& path, const std::string& value) {
    std::ofstream file(path);
    file << value;
}

template <typename T>
void value(std::ofstream& file, T v) { file.write(reinterpret_cast<const char*>(&v), sizeof v); }

void tensor(std::ofstream& file, const std::string& name, const std::vector<uint32_t>& shape, bool bias = false,
            bool nonfinite = false, float constant = 0) {
    size_t count = 1;
    for (uint32_t dim : shape) count *= dim;
    value(file, (uint32_t) name.size());
    value(file, (uint32_t) shape.size());
    value(file, (uint64_t) (count * sizeof(float)));
    file.write(reinterpret_cast<const char*>(shape.data()), shape.size() * sizeof(uint32_t));
    file.write(name.data(), name.size());
    std::vector<float> values(count, constant);
    if (bias) for (size_t i = 0; i < count; ++i) values[i] = .01f * (float) (i % shape.back());
    if (nonfinite) values[0] = std::numeric_limits<float>::quiet_NaN();
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
}

void weights(const std::string& path, bool nonfinite = false, bool zero_std = false) {
    constexpr int layers = 2, experts = 4, width = 2, hidden = 2;
    std::ofstream file(path, std::ios::binary);
    auto header = [&](uint64_t total) {
        file.write("BSTGRU01", 8);
        for (uint32_t v : {6u, (uint32_t) layers, (uint32_t) experts, (uint32_t) width, (uint32_t) hidden, 4u, 27u}) value(file, v);
        value(file, total);
    };
    header(0);
    tensor(file, "expert_embedding.weight", {experts, width});
    tensor(file, "gru.bias_hh", {3 * hidden});
    tensor(file, "gru.bias_ih", {3 * hidden});
    tensor(file, "gru.weight_hh", {3 * hidden, hidden});
    tensor(file, "gru.weight_ih", {3 * hidden, 4 * width});
    tensor(file, "horizon_embedding.weight", {4, width});
    tensor(file, "initial_hidden", {layers, hidden});
    tensor(file, "layer_embedding.weight", {layers, width});
    tensor(file, "mode_embedding.weight", {2, width});
    tensor(file, "next_bias", {2, layers, experts}, false, nonfinite);
    tensor(file, "next_query.bias", {width});
    tensor(file, "next_query.weight", {width, hidden + 5 * width});
    tensor(file, "reuse_bias", {4, layers, experts}, true);
    tensor(file, "reuse_history.weight", {4, 6});
    tensor(file, "reuse_query.bias", {width});
    tensor(file, "reuse_query.weight", {width, hidden + 5 * width});
    tensor(file, "context_input.weight", {width, 16});
    tensor(file, "prompt_input.weight", {width, 56});
    tensor(file, "context_mean", {layers, 16});
    tensor(file, "context_std", {layers, 16}, false, false, zero_std ? 0.f : 1.f);
    tensor(file, "prompt_mean", {56});
    tensor(file, "prompt_std", {56}, false, false, 1.f);
    tensor(file, "residual.input.weight", {64, 128});
    tensor(file, "residual.input.bias", {64});
    tensor(file, "residual.output.weight", {4, 64});
    tensor(file, "residual.output.bias", {4});
    tensor(file, "residual.scale", {1}, false, false, 4.f);
    const uint64_t total = (uint64_t) file.tellp();
    file.seekp(0);
    header(total);
}

void package(const std::string& directory, const std::string& library) {
    std::filesystem::create_directories(directory);
    const std::string basename = std::filesystem::path(library).stem().string();
    text(directory + "/policy.json", R"({
  "format": 1,
  "runtime": {"abi": "1", "library": ")" + basename + R"(", "weights": "weights.rmodel"},
  "architecture": {"name": "gru-residual-v1", "definition": "architecture.json"},
  "training": {"definition": "training.json"}
})");
    text(directory + "/architecture.json", R"({"format":1,"name":"gru-residual-v1","inputs":"basalt.expert-cache.observations.v1"})");
    text(directory + "/training.json", R"({"module":"training.py","entry_point":"train"})");
    text(directory + "/training.py", "def train(options):\n    return options\n");
}

}  // namespace

int main() {
    const std::string directory = std::string(BASALT_TEST_TMPDIR) + "/expert-policy-test";
    std::filesystem::remove_all(directory);
    const std::string library = std::filesystem::path(BASALT_EXPERT_POLICY_LIBRARY).filename().string();
    package(directory, library);
    std::filesystem::copy_file(BASALT_EXPERT_POLICY_LIBRARY, directory + "/" + library);
    weights(directory + "/weights.rmodel");

    basalt::core::ExpertPolicyRequirements requirements;
    std::string err;
    check(basalt::core::expert_policy_requirements(directory, 2, 4, requirements, err), "package requirements load");
    check(requirements.router_context == 16 && requirements.prompt_features == 56, "input dimensions come from the plugin");
    check(requirements.inputs == (BASALT_EXPERT_POLICY_ROUTER_CONTEXT | BASALT_EXPERT_POLICY_PROMPT_FEATURES |
                                 BASALT_EXPERT_POLICY_SCALAR_ONLY | BASALT_EXPERT_POLICY_SINGLE_SESSION),
          "runtime restrictions come from the plugin");

    basalt::core::ExpertPolicyPackage policy;
    check(policy.open(directory, 2, 4, {}, 0, 0, err), "valid package opens");
    if (!policy.enabled()) std::fprintf(stderr, "%s\n", err.c_str());
    check(policy.architecture() == "gru-residual-v1" && policy.needs_context() && policy.scalar_only() && policy.single_session(),
          "engine exposes only generic package capabilities");
    const int32_t ids[2] = {1, 2};
    const float context[16] = {}, prompt[56] = {};
    policy.begin_token(1);
    policy.start_layer(0, ids, 2, nullptr, nullptr, context, prompt);
    const double initial = policy.score(0, 3, BASALT_EXPERT_POLICY_HOME_RAM);
    check(std::isfinite(initial) && policy.valid(), "scores remain finite");
    check(initial > policy.score(0, 0, BASALT_EXPERT_POLICY_HOME_RAM), "reuse weights control candidate scores");
    policy.note(0, 1);
    policy.finish_layer(0);
    policy.begin_token(2);
    policy.start_layer(0, ids, 2, nullptr, nullptr, context, prompt);
    check(std::isfinite(policy.score(0, 1, BASALT_EXPERT_POLICY_HOME_RAM)), "recurrent state updates");
    policy.reset();
    policy.begin_token(1);
    policy.start_layer(0, ids, 2, nullptr, nullptr, context, prompt);
    check(policy.score(0, 3, BASALT_EXPERT_POLICY_HOME_RAM) == initial, "reset restores exact scores");
    check(!policy.open(directory, 2, 5, {}, 0, 0, err), "wrong expert geometry is refused");
    check(!policy.open(directory, 3, 4, {}, 0, 0, err), "wrong layer geometry is refused");
    check(!policy.open(directory, 41, 4, {}, 0, 0, err), "unsupported architecture geometry is refused");

    weights(directory + "/weights.rmodel", true);
    check(!policy.open(directory, 2, 4, {}, 0, 0, err), "non-finite weights are refused");
    weights(directory + "/weights.rmodel", false, true);
    check(!policy.open(directory, 2, 4, {}, 0, 0, err), "invalid normalization is refused");
    weights(directory + "/weights.rmodel");
    text(directory + "/training.json", R"({"module":"../training.py","entry_point":"train"})");
    check(!basalt::core::expert_policy_requirements(directory, 2, 4, requirements, err), "package-relative path escape is refused");
    text(directory + "/training.json", R"({"module":"training.py","entry_point":"train"})");
    text(directory + "/architecture.json", R"({"format":1,"name":"other","inputs":"basalt.expert-cache.observations.v1"})");
    check(!basalt::core::expert_policy_requirements(directory, 2, 4, requirements, err), "architecture mismatch is refused");
    text(directory + "/policy.json", R"({"format":1,"runtime":{"abi":"1","library":"missing.so","weights":"weights.rmodel"},
      "architecture":{"name":"gru-residual-v1","definition":"architecture.json"},"training":{"definition":"training.json"}})");
    text(directory + "/architecture.json", R"({"format":1,"name":"gru-residual-v1","inputs":"basalt.expert-cache.observations.v1"})");
    check(!basalt::core::expert_policy_requirements(directory, 2, 4, requirements, err), "missing plugin is refused");
    std::filesystem::remove_all(directory);
    if (failures == 0) std::puts("expert_policy_package_test: OK");
    return failures != 0;
}
