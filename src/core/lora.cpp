#include "basalt/core/lora.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/sha256.hpp"

#include <charconv>
#include <climits>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace basalt::core {
namespace {

std::string_view trim(std::string_view value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == value.npos) return {};
    return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

bool drive_colon(std::string_view value, size_t colon) {
    const auto letter = value.front();
    return colon == 1 && ((letter >= 'A' && letter <= 'Z') || (letter >= 'a' && letter <= 'z'));
}

float factor_value(const uint8_t* data, uint32_t type) {
    if (type == 0) {
        float value;
        std::memcpy(&value, data, sizeof value);
        return value;
    }
    return type == 1 ? fp16_to_fp32(read_u16(data)) : bf16_to_fp32(read_u16(data));
}

} // namespace

bool append_lora_specs(std::string_view list, std::vector<LoraSpec>& out, std::string& err) {
    std::vector<LoraSpec> parsed;
    for (;;) {
        const auto comma = list.find(',');
        const auto item = trim(list.substr(0, comma));
        if (item.empty()) {
            err = "--lora: expected FILE[:SCALE]";
            return false;
        }
        auto path = item;
        float scale = 1.0f;
        const auto colon = item.rfind(':');
        if (colon != item.npos && !drive_colon(item, colon)) {
            path = trim(item.substr(0, colon));
            auto number = trim(item.substr(colon + 1));
            if (number.starts_with('+') && !number.substr(1).starts_with('-')) number.remove_prefix(1);
            const auto result = number.empty() ? std::from_chars_result{} :
                std::from_chars(number.data(), number.data() + number.size(), scale);
            if (number.empty() || result.ec != std::errc{} || result.ptr != number.data() + number.size() ||
                !std::isfinite(scale)) {
                err = "--lora: malformed scale in '" + std::string(item) + "'";
                return false;
            }
        }
        if (path.empty()) {
            err = "--lora: missing file before scale in '" + std::string(item) + "'";
            return false;
        }
        parsed.push_back({std::string(path), scale});
        if (comma == list.npos) break;
        list.remove_prefix(comma + 1);
    }
    for (auto& spec : parsed) out.push_back(std::move(spec));
    return true;
}

std::vector<float> LoraFactor::to_float() const {
    std::vector<float> values((size_t) ne0 * ne1);
    const size_t width = type == 0 ? 4 : 2;
    for (size_t i = 0; i < values.size(); ++i) values[i] = factor_value(data + i * width, type);
    return values;
}

bool load_lora(const LoraSpec& spec, LoraAdapter& out, std::string& err) {
    try {
        auto file = std::make_shared<GgufFile>(spec.path);
        const auto* kind = file->get("general.type");
        const auto* type = file->get("adapter.type");
        const auto* arch = file->get("general.architecture");
        const auto* alpha = file->get("adapter.lora.alpha");
        if (file->is_virtual() || !kind || kind->s != "adapter" || !type || type->s != "lora" || !arch || arch->s.empty())
            throw std::runtime_error("expected a GGUF LoRA adapter with an architecture");
        if (!alpha || !alpha->is_num() || alpha->type == MetaType::BOOL || !std::isfinite((float) alpha->num()) ||
            !std::isfinite(spec.scale))
            throw std::runtime_error("expected a finite adapter.lora.alpha and user scale");

        std::map<std::string, LoraPair> pairs;
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        const uint64_t payload = file->file_size() - file->data_start();
        for (const auto& t : file->tensors()) {
            const bool is_a = t.name.ends_with(".lora_a");
            if (t.name.size() <= 7 || (!is_a && !t.name.ends_with(".lora_b")))
                throw std::runtime_error("unexpected tensor " + t.name);
            if (t.type != 0 && t.type != 1 && t.type != 30)
                throw std::runtime_error("LoRA factors must be F32, F16 or BF16: " + t.name);
            const uint64_t bytes = tensor_payload_bytes(t);
            if (t.shape.size() != 2 || t.shape[0] > INT_MAX || t.shape[1] > INT_MAX || !bytes)
                throw std::runtime_error("invalid factor shape for " + t.name);
            if (t.offset > payload || bytes > payload - t.offset || t.offset % file->alignment() != 0)
                throw std::runtime_error("invalid factor payload for " + t.name);
            spans.emplace_back(t.offset, t.offset + bytes);
            auto& pair = pairs[t.name.substr(0, t.name.size() - 7)];
            (is_a ? pair.a : pair.b) = {file->tensor_data(t), (int) t.shape[0], (int) t.shape[1], t.type};
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second) throw std::runtime_error("overlapping LoRA factor payloads");
        if (pairs.empty()) throw std::runtime_error("no LoRA tensor pairs");

        LoraAdapter loaded;
        loaded.architecture = arch->s;
        for (auto& [name, pair] : pairs) {
            if (!pair.a.data || !pair.b.data) throw std::runtime_error("unmatched LoRA factor for " + name);
            if (pair.a.ne1 != pair.b.ne0) throw std::runtime_error("LoRA rank mismatch for " + name);
            pair.target = name;
            pair.scale = spec.scale * ((float) alpha->num() / (float) pair.a.ne1);
            if (!std::isfinite(pair.scale)) throw std::runtime_error("non-finite effective scale for " + name);
            if (pair.scale != 0.0f) {
                for (const LoraFactor& factor : {pair.a, pair.b}) {
                    const size_t width = factor.type == 0 ? 4 : 2;
                    const size_t count = (size_t) factor.ne0 * factor.ne1;
                    for (size_t i = 0; i < count; ++i)
                        if (!std::isfinite(factor_value(factor.data + i * width, factor.type)))
                            throw std::runtime_error("non-finite LoRA factor for " + name);
                }
            }
            loaded.pairs.push_back(std::move(pair));
        }
        loaded.sha256 = sha256_hex(file->file_contents());
        loaded.file = std::move(file);
        out = std::move(loaded);
        return true;
    } catch (const std::exception& e) {
        err = "--lora " + spec.path + ": " + e.what();
        return false;
    }
}

} // namespace basalt::core
