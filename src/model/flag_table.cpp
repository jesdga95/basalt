// src/model/flag_table.cpp - finds a flag's row and reads its value as the row says.
#include "basalt/model/flag_table.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>

namespace basalt::model {
namespace {

// Each list reads flag_table.inc with the macros of the rows it wants filled in.
constexpr FlagRow kRows[] = {
#define BASALT_FLAG(id, name, kind, common, eq, models, min_models, min, choices, error, area) \
    {Flag::id, name, FlagKind::kind, common, eq, models, min_models, min, choices, error, area},
#define BASALT_FLAG_SHORT(...)
#define BASALT_FLAG_COMMAND(...)
#include "basalt/model/flag_table.inc"
#undef BASALT_FLAG
#undef BASALT_FLAG_SHORT
#undef BASALT_FLAG_COMMAND
};

struct Name {
    Flag id;
    const char* name;
    bool command;
};
constexpr Name kNames[] = {   // every flag, in the order of the enum
#define BASALT_FLAG(id, name, ...) {Flag::id, name, false},
#define BASALT_FLAG_SHORT(...)
#define BASALT_FLAG_COMMAND(id, name) {Flag::id, name, true},
#include "basalt/model/flag_table.inc"
#undef BASALT_FLAG
#undef BASALT_FLAG_SHORT
#undef BASALT_FLAG_COMMAND
};

constexpr Name kShort[] = {
#define BASALT_FLAG(...)
#define BASALT_FLAG_SHORT(text, id) {Flag::id, text, false},
#define BASALT_FLAG_COMMAND(...)
#include "basalt/model/flag_table.inc"
#undef BASALT_FLAG
#undef BASALT_FLAG_SHORT
#undef BASALT_FLAG_COMMAND
};

/// The bit of a model in a row's masks: its place in BASALT_KNOWN_MODELS, the comma list of every model Basalt ships
/// (cmake/models.cmake; the rows are written for that order, which cmake/flag_table.cmake checks). 0 for another name.
uint32_t model_bit(const char* arch, size_t n) {
    uint32_t bit = 1;
    for (const char* p = BASALT_KNOWN_MODELS; *p != '\0'; bit <<= 1) {
        const char* end = std::strchr(p, ',');
        const size_t len = end != nullptr ? (size_t) (end - p) : std::strlen(p);
        if (len == n && std::strncmp(p, arch, n) == 0) return bit;
        p += len + (end != nullptr ? 1 : 0);
    }
    return 0;
}

const FlagRow* row_of(Flag id) {
    for (const FlagRow& row : kRows)
        if (row.id == id) return &row;
    return nullptr;
}

bool takes(const FlagRow& row, const char* arch) {
    if (arch == nullptr) return row.common;
    const bool named = (row.models & model_bit(arch, std::strlen(arch))) != 0;
    return row.common ? !named : named;
}

bool is_choice(const FlagRow& row, const char* text) {
    const size_t n = std::strlen(text);
    for (const char* p = row.choices; *p != '\0';) {
        const char* end = std::strchr(p, '|');
        const size_t len = end != nullptr ? (size_t) (end - p) : std::strlen(p);
        if (len == n && std::strncmp(p, text, n) == 0) return true;
        p += len + (end != nullptr ? 1 : 0);
    }
    return false;
}

}  // namespace

const char* flag_name(Flag id) { return kNames[(int) id].name; }

const FlagRow* find_flag(const std::string& word, const char* arch) {
    for (const Name& s : kShort)
        if (word == s.name) {
            const FlagRow* row = row_of(s.id);
            return row != nullptr && takes(*row, arch) ? row : nullptr;
        }
    for (const FlagRow& row : kRows) {
        const size_t n = std::strlen(row.name);
        const bool same = word == row.name || (row.eq && word.size() > n && word[n] == '=' && word.compare(0, n, row.name) == 0);
        if (same) return takes(row, arch) ? &row : nullptr;
    }
    return nullptr;
}

bool read_flag(const FlagRow& row, const char* arch, FlagArgs& args, FlagValue& value, int& code) {
    switch (row.kind) {
    case FlagKind::Switch:
    case FlagKind::Custom:
        return true;
    case FlagKind::String:
        value.text = args.next(row.name);
        return true;
    case FlagKind::Int:
    case FlagKind::I64: {
        value.text = args.next(row.name);
        value.number = row.kind == FlagKind::Int ? std::atoi(value.text) : std::atoll(value.text);
        const bool raised = arch == nullptr ? row.min_models != 0 : (row.min_models & model_bit(arch, std::strlen(arch))) != 0;
        if (raised) value.number = std::max(value.number, row.min);
        return true;
    }
    case FlagKind::F64:
        value.text = args.next(row.name);
        value.real = std::atof(value.text);
        return true;
    case FlagKind::CountI32:
    case FlagKind::CountMib: {
        value.text = args.next(row.name);
        const char* end = value.text + std::strlen(value.text);
        int64_t number = 0;
        const auto result = std::from_chars(value.text, end, number);
        const int64_t limit = row.kind == FlagKind::CountI32 ? INT32_MAX : INT64_MAX / (1024 * 1024);
        if (result.ec != std::errc{} || result.ptr != end || number < 0 || number > limit) {
            basalt::log::error("basalt", "%s needs a nonnegative integer within range", row.name);
            code = 2;
            return false;
        }
        value.number = number;
        return true;
    }
    case FlagKind::Choice: {
        value.text = args.next(row.name);
        if (is_choice(row, value.text)) return true;
        std::string text = row.error;
        if (const size_t at = text.find("{value}"); at != std::string::npos) text.replace(at, 7, value.text);
        basalt::log::error(row.area, "%s", text.c_str());
        code = 2;
        return false;
    }
    }
    return true;
}

std::vector<const char*> built_flag_names() {
    uint32_t built = 0;
    const char* list = BASALT_BUILT_MODELS;   // a comma list (cmake/models.cmake)
    for (const char* p = list; *p != '\0';) {
        const char* end = std::strchr(p, ',');
        const size_t len = end != nullptr ? (size_t) (end - p) : std::strlen(p);
        built |= model_bit(p, len);
        p += len + (end != nullptr ? 1 : 0);
    }
    std::vector<const char*> names;
    for (const Name& name : kNames) {
        const FlagRow* row = name.command ? nullptr : row_of(name.id);
        if (row == nullptr || row->common || (row->models & built) != 0) names.push_back(name.name);
    }
    return names;
}

}  // namespace basalt::model
