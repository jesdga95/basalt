// src/model/cvec_flags.cpp - see basalt/model/cvec_flags.hpp.
#include "basalt/model/cvec_flags.hpp"

#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"

#include <cstdlib>
#include <sstream>

namespace basalt::model {

bool read_cvec_flag(const FlagRow& row, const FlagValue& value, FlagArgs& args, CvecFlags& c, int& code) {
    switch (row.id) {
    case Flag::control_vector: c.files.push_back({value.text != nullptr ? value.text : "", 1.0f}); return true;
    case Flag::control_vector_scaled: {
        // FILE:SCALE, comma-separated; the last colon splits
        std::stringstream list(args.next(row.name));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                basalt::log::error("basalt", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                code = 2;
                return true;
            }
            c.files.push_back({item.substr(0, colon), sc});
        }
        return true;
    }
    case Flag::control_vector_layer_range: {
        FlagValue first, last;
        if (!read_number(row.name, args.next(row.name), FlagKind::Int, first, code)) return true;
        if (!read_number(row.name, args.next(row.name), FlagKind::Int, last, code)) return true;
        c.first = (int) first.number;
        c.last = (int) last.number;
        return true;
    }
    case Flag::cvec_mode: c.project = value.text != nullptr && std::string(value.text) == "project"; return true;
    case Flag::cvec_dir: {
        const std::string d = args.next(row.name);
        if (d == "per-layer") {
            c.single = -1;
        } else if (d.rfind("single:", 0) == 0) {
            FlagValue layer;
            if (!read_number(row.name, d.c_str() + 7, FlagKind::Int, layer, code)) return true;
            c.single = (int) layer.number;
        } else {
            basalt::log::error("basalt", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str());
            code = 2;
        }
        return true;
    }
    default: return false;
    }
}

}  // namespace basalt::model
