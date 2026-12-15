#include "basalt/core/expert_policy_package.hpp"

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>

namespace basalt::core {
namespace {

using Entry = const BasaltExpertPolicyApiV1* (*)();

struct Manifest {
    std::string path, directory, library, weights, architecture, architecture_definition;
};

bool json_file(const std::string& path, Json& out, std::string& err) {
    std::error_code ec;
    const uint64_t bytes = std::filesystem::file_size(path, ec);
    if (ec || bytes == 0 || bytes > (1u << 20)) {
        err = "expert policy package: invalid JSON file size: " + path;
        return false;
    }
    std::vector<uint8_t> raw;
    if (!read_range(FileRange(path), raw, err)) return false;
    if (!parse_json((const char*) raw.data(), raw.size(), out, err) || !out.is_object()) {
        err = "expert policy package: cannot parse " + path + (err.empty() ? "" : ": " + err);
        return false;
    }
    return true;
}

bool member_name(const Json& object, const char* key, std::string& value, std::string& err) {
    const Json* item = object.get(key);
    if (!item || !item->is_string() || item->s.empty() || item->s.size() > 127 ||
        std::filesystem::path(item->s).filename().string() != item->s || item->s == "." || item->s == "..") {
        err = std::string("expert policy package: invalid or missing ") + key;
        return false;
    }
    value = item->s;
    return true;
}

bool load_manifest(const std::string& package, Manifest& manifest, std::string& err) {
    std::string path = package;
    if (std::filesystem::is_directory(path)) path += "/policy.json";
    Json root;
    if (!json_file(path, root, err)) return false;
    const Json* format = root.get("format");
    const Json* runtime = root.get("runtime");
    const Json* architecture = root.get("architecture");
    const Json* training = root.get("training");
    if (!format || format->num() != 1 || !runtime || !runtime->is_object() || !architecture || !architecture->is_object() ||
        !training || !training->is_object()) {
        err = "expert policy package: expected format 1, runtime, architecture and training objects";
        return false;
    }
    if (!member_name(*runtime, "abi", manifest.architecture, err)) return false;
    if (manifest.architecture != std::to_string(BASALT_EXPERT_POLICY_ABI_VERSION)) {
        err = "expert policy package: incompatible runtime ABI";
        return false;
    }
    if (!member_name(*architecture, "name", manifest.architecture, err) ||
        !member_name(*architecture, "definition", manifest.architecture_definition, err)) return false;
    Json definition, recipe;
    std::string directory = std::filesystem::path(path).parent_path().string();
    if (directory.empty()) directory = ".";
    std::string definition_name;
    if (!json_file(directory + "/" + manifest.architecture_definition, definition, err) ||
        !member_name(definition, "name", definition_name, err) || definition_name != manifest.architecture) {
        err = "expert policy package: architecture definition does not match its manifest";
        return false;
    }
    if (definition.get("format") == nullptr || definition.get("format")->num() != 1 ||
        definition.get("inputs") == nullptr || !definition.get("inputs")->is_string() ||
        definition.get("inputs")->s != "basalt.expert-cache.observations.v1") {
        err = "expert policy package: incompatible architecture definition or input contract";
        return false;
    }
    std::string training_path;
    if (!member_name(*training, "definition", training_path, err) || !json_file(directory + "/" + training_path, recipe, err) ||
        !member_name(recipe, "module", training_path, err) || recipe.get("entry_point") == nullptr ||
        !recipe.get("entry_point")->is_string() || recipe.get("entry_point")->s.empty()) {
        err = "expert policy package: training definition needs a module and entry point";
        return false;
    }
    std::error_code ec;
    const uint64_t training_bytes = std::filesystem::file_size(directory + "/" + training_path, ec);
    if (ec || training_bytes == 0 || training_bytes > (1u << 20)) {
        err = "expert policy package: training module is missing or too large";
        return false;
    }
    if (!member_name(*runtime, "library", manifest.library, err) ||
        !member_name(*runtime, "weights", manifest.weights, err)) return false;
    manifest.path = path;
    manifest.directory = directory;
    return true;
}

bool open_library(const std::string& package, platform::DynLib& library, const BasaltExpertPolicyApiV1*& api,
                  Manifest& manifest, std::string& err) {
    if (!load_manifest(package, manifest, err)) return false;
    library = platform::DynLib::open_app(platform::DynLib::unversioned_name(manifest.library), manifest.directory);
    if (!library) {
        err = "expert policy package: cannot load " + manifest.library;
        return false;
    }
    Entry entry = library.sym<Entry>(BASALT_EXPERT_POLICY_ENTRY);
    api = entry ? entry() : nullptr;
    if (!api || api->abi_version != BASALT_EXPERT_POLICY_ABI_VERSION || api->struct_size != sizeof(*api) ||
        !api->architecture || !api->requirements || !api->create || !api->destroy || !api->reset || !api->start_layer ||
        !api->score || manifest.architecture != api->architecture) {
        err = "expert policy package: invalid ABI entry or architecture mismatch";
        api = nullptr;
        return false;
    }
    const BasaltExpertPolicyRequirements* req = api->requirements();
    if (!req || req->struct_size != sizeof(*req) || (req->inputs & ~(31u)) != 0 ||
        ((req->inputs & BASALT_EXPERT_POLICY_ROUTER_CONTEXT) != 0) != (req->router_context_count != 0) ||
        ((req->inputs & BASALT_EXPERT_POLICY_PROMPT_FEATURES) != 0) != (req->prompt_feature_count != 0) ||
        req->router_context_count > 64 || req->prompt_feature_count > 4096) {
        err = "expert policy package: invalid input requirements";
        api = nullptr;
        return false;
    }
    return true;
}

}  // namespace

struct ExpertPolicyPackage::State {
    int layers = 0, experts = 0, words = 0;
    uint64_t token = 0;
    std::vector<int64_t> last, gap, count;
    std::vector<float> heat32, heat256, feature_heat32, feature_heat256, shared;
    std::vector<double> profile_rank;
    std::vector<uint64_t> previous, current;
};

bool expert_policy_requirements(const std::string& package, int layers, int experts, ExpertPolicyRequirements& out,
                                std::string& err) {
    if (layers < 1 || experts < 1) {
        err = "expert policy package: invalid model geometry";
        return false;
    }
    platform::DynLib library;
    const BasaltExpertPolicyApiV1* api = nullptr;
    Manifest manifest;
    if (!open_library(package, library, api, manifest, err)) return false;
    const auto* req = api->requirements();
    out = {req->inputs, req->router_context_count, req->prompt_feature_count};
    return true;
}

ExpertPolicyPackage::ExpertPolicyPackage() = default;

ExpertPolicyPackage::~ExpertPolicyPackage() {
    if (model_ && api_) api_->destroy(model_);
}

bool ExpertPolicyPackage::open(const std::string& package, int layers, int experts, const std::vector<int32_t>& rank,
                               int main_homes, int gpu_per_layer, std::string& err) {
    if (model_) {
        api_->destroy(model_);
        model_ = nullptr;
    }
    valid_ = true;
    error_.clear();
    Manifest manifest;
    if (!open_library(package, library_, api_, manifest, err)) return false;
    const auto* req = api_->requirements();
    requirements_ = {req->inputs, req->router_context_count, req->prompt_feature_count};
    architecture_ = api_->architecture;
    if (!rank.empty() && rank.size() != (size_t) layers * experts) {
        err = "expert policy package: expert rank has the wrong size";
        return false;
    }
    const std::string weights = manifest.directory + "/" + manifest.weights;
    const std::string& config_package = manifest.path;
    BasaltExpertPolicyConfig config{sizeof(config), BASALT_EXPERT_POLICY_ABI_VERSION, weights.c_str(), config_package.c_str(),
                                    (uint32_t) layers, (uint32_t) experts};
    char message[512] = {};
    model_ = api_->create(&config, message, sizeof(message));
    if (!model_) {
        err = "expert policy package: ";
        err += message[0] ? message : "could not create the model";
        return false;
    }
    auto state = std::make_unique<State>();
    state->layers = layers;
    state->experts = experts;
    state->words = (experts + 63) / 64;
    const size_t n = (size_t) layers * experts;
    state->last.assign(n, -1);
    state->gap.assign(n, 0);
    state->count.assign(n, 0);
    state->heat32.assign(n, 0);
    state->heat256.assign(n, 0);
    state->feature_heat32.assign(n, 0);
    state->feature_heat256.assign(n, 0);
    state->shared.assign(n, 0);
    state->profile_rank.assign(n, 0);
    state->previous.assign((size_t) layers * state->words, 0);
    state->current.assign(state->previous.size(), 0);
    for (int l = 0; l < layers; ++l)
        for (int r = 0; r < experts; ++r) {
            const int e = rank.empty() ? r : rank[(size_t) l * experts + r];
            state->profile_rank[(size_t) l * experts + e] = (double) r / std::max(experts - 1, 1);
            state->shared[(size_t) l * experts + e] = r >= main_homes && r < gpu_per_layer ? 1.0f : 0.0f;
        }
    state_ = std::move(state);
    layer_.struct_size = sizeof(layer_);
    reset();
    return true;
}

void ExpertPolicyPackage::begin_token(uint64_t token) {
    if (!state_) return;
    if (state_->token / 32 != token / 32) for (float& h : state_->heat32) h *= 0.5f;
    if (state_->token / 256 != token / 256) for (float& h : state_->heat256) h *= 0.5f;
    if (token > 1) {
        const uint64_t current = token - 1, previous = token - 2;
        if (current / 32 != previous / 32) for (float& h : state_->feature_heat32) h *= 0.5f;
        if (current / 256 != previous / 256) for (float& h : state_->feature_heat256) h *= 0.5f;
    }
    state_->token = token;
}

void ExpertPolicyPackage::start_layer(int layer, const int32_t* ids, int k, const float* router_logits,
                                      const float* router_bias, const float* router_context, const float* prompt_features) {
    if (!model_ || layer < 0 || layer >= state_->layers) return;
    const int w = state_->words;
    uint64_t* current = state_->current.data() + (size_t) layer * w;
    const uint64_t* previous = state_->previous.data() + (size_t) layer * w;
    std::fill(current, current + w, 0);
    for (int i = 0; i < k; ++i)
        if (ids[i] >= 0 && ids[i] < state_->experts) current[(size_t) ids[i] / 64] |= 1ull << ((size_t) ids[i] % 64);
    int intersection = 0, combined = 0;
    for (int i = 0; i < w; ++i) {
        intersection += std::popcount(current[i] & previous[i]);
        combined += std::popcount(current[i] | previous[i]);
    }
    layer_.token = state_->token;
    layer_.layer = (uint32_t) layer;
    layer_.selected = ids;
    layer_.selected_count = (uint32_t) k;
    layer_.selected_jaccard = combined > 0 ? (double) intersection / combined : 0;
    layer_.router_logits = router_logits;
    layer_.router_bias = router_bias;
    layer_.router_context = router_context;
    layer_.router_context_count = router_context ? requirements_.router_context : 0;
    layer_.prompt_features = prompt_features;
    layer_.prompt_feature_count = prompt_features ? requirements_.prompt_features : 0;
    char message[512] = {};
    if (!api_->start_layer(model_, &layer_, message, sizeof(message))) {
        valid_ = false;
        error_ = message[0] ? message : "policy start_layer failed";
    }
}

void ExpertPolicyPackage::note(int layer, int expert) {
    const size_t i = (size_t) layer * state_->experts + expert;
    if (state_->last[i] >= 0) state_->gap[i] = state_->token - (uint64_t) state_->last[i];
    state_->last[i] = (int64_t) state_->token;
    state_->heat32[i] += 1.0f;
    state_->heat256[i] += 1.0f;
    state_->feature_heat32[i] += 1.0f;
    state_->feature_heat256[i] += 1.0f;
    ++state_->count[i];
}

void ExpertPolicyPackage::finish_layer(int layer) {
    const size_t at = (size_t) layer * state_->words;
    std::copy(state_->current.begin() + at, state_->current.begin() + at + state_->words, state_->previous.begin() + at);
}

void ExpertPolicyPackage::reset() {
    if (!state_) return;
    std::fill(state_->last.begin(), state_->last.end(), -1);
    std::fill(state_->gap.begin(), state_->gap.end(), 0);
    std::fill(state_->count.begin(), state_->count.end(), 0);
    std::fill(state_->heat32.begin(), state_->heat32.end(), 0);
    std::fill(state_->heat256.begin(), state_->heat256.end(), 0);
    std::fill(state_->feature_heat32.begin(), state_->feature_heat32.end(), 0);
    std::fill(state_->feature_heat256.begin(), state_->feature_heat256.end(), 0);
    std::fill(state_->previous.begin(), state_->previous.end(), 0);
    std::fill(state_->current.begin(), state_->current.end(), 0);
    state_->token = 0;
    if (model_) api_->reset(model_);
    valid_ = true;
    error_.clear();
}

double ExpertPolicyPackage::score(int layer, int expert, int home) {
    if (!model_ || !valid_) return 0;
    const size_t i = (size_t) layer * state_->experts + expert;
    BasaltExpertPolicyCandidate candidate{};
    candidate.struct_size = sizeof(candidate);
    candidate.layer = &layer_;
    candidate.expert = (uint32_t) expert;
    candidate.home = (uint32_t) home;
    candidate.last_token = state_->last[i] < 0 ? UINT64_MAX : (uint64_t) state_->last[i];
    candidate.previous_gap = (uint64_t) state_->gap[i];
    candidate.use_count = (uint64_t) state_->count[i];
    candidate.heat32 = state_->heat32[i];
    candidate.heat256 = state_->heat256[i];
    candidate.feature_heat32 = state_->feature_heat32[i];
    candidate.feature_heat256 = state_->feature_heat256[i];
    candidate.profile_rank = state_->profile_rank[i];
    candidate.gpu_copy = state_->shared[i] != 0;
    const double value = api_->score(model_, &candidate);
    if (!std::isfinite(value)) {
        valid_ = false;
        error_ = "policy returned a non-finite score";
        return 0;
    }
    return value;
}

}  // namespace basalt::core
