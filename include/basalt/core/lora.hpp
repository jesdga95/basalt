#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace basalt {
class GgufFile;

namespace core {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

bool append_lora_specs(std::string_view list, std::vector<LoraSpec>& out, std::string& err);

struct LoraFactor {
    const uint8_t* data = nullptr;
    int ne0 = 0;
    int ne1 = 0;
    uint32_t type = 0;

    std::vector<float> to_float() const;
};

struct LoraPair {
    std::string target;
    LoraFactor a;
    LoraFactor b;
    float scale = 0.0f;
};

struct LoraAdapter {
    std::string architecture;
    std::string sha256;
    std::vector<LoraPair> pairs;
    std::shared_ptr<const GgufFile> file;  // owns the payloads referenced by the factors
};

bool load_lora(const LoraSpec& spec, LoraAdapter& out, std::string& err);

} // namespace core
} // namespace basalt
