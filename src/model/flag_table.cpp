// src/model/flag_table.cpp - finds a flag's row and reads its value as the row says.
#include "basalt/model/flag_table.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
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
#define BASALT_FLAG_CHOICES_EXCEPT(...)
#include "basalt/model/flag_table.inc"
#undef BASALT_FLAG
#undef BASALT_FLAG_SHORT
#undef BASALT_FLAG_COMMAND
#undef BASALT_FLAG_CHOICES_EXCEPT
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
#define BASALT_FLAG_CHOICES_EXCEPT(...)
#include "basalt/model/flag_table.inc"
#undef BASALT_FLAG
#undef BASALT_FLAG_SHORT
#undef BASALT_FLAG_COMMAND
#undef BASALT_FLAG_CHOICES_EXCEPT
};

constexpr Name kShort[] = {
#define BASALT_FLAG(...)
#define BASALT_FLAG_SHORT(text, id) {Flag::id, text, false},
#define BASALT_FLAG_COMMAND(...)
#define BASALT_FLAG_CHOICES_EXCEPT(...)
#include "basalt/model/flag_table.inc"
#undef BASALT_FLAG
#undef BASALT_FLAG_SHORT
#undef BASALT_FLAG_COMMAND
#undef BASALT_FLAG_CHOICES_EXCEPT
};

/// A Choice's values some models do not take (data/flags.toml's choices_except), with the error text of one.
struct ChoiceExcept {
    Flag id;
    uint32_t models;      // a bit per model, as a row's
    const char* values;   // `|` between them
    const char* error;    // "" is the row's error text
};
constexpr ChoiceExcept kChoiceExcepts[] = {
#define BASALT_FLAG(...)
#define BASALT_FLAG_SHORT(...)
#define BASALT_FLAG_COMMAND(...)
#define BASALT_FLAG_CHOICES_EXCEPT(id, models, values, error) {Flag::id, models, values, error},
#include "basalt/model/flag_table.inc"
#undef BASALT_FLAG
#undef BASALT_FLAG_SHORT
#undef BASALT_FLAG_COMMAND
#undef BASALT_FLAG_CHOICES_EXCEPT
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

bool in_words(const char* words, const char* text) {
    const size_t n = std::strlen(text);
    for (const char* p = words; *p != '\0';) {
        const char* end = std::strchr(p, '|');
        const size_t len = end != nullptr ? (size_t) (end - p) : std::strlen(p);
        if (len == n && std::strncmp(p, text, n) == 0) return true;
        p += len + (end != nullptr ? 1 : 0);
    }
    return false;
}

/// The error text of a Choice's refused value, nullptr when the model `arch` takes it: a word in the row's choices
/// unless a choices_except row of this model names it (then that row's error, or the row's when it has none).
const char* choice_refusal(const FlagRow& row, const char* arch, const char* text) {
    if (arch != nullptr) {
        const uint32_t bit = model_bit(arch, std::strlen(arch));
        for (const ChoiceExcept& x : kChoiceExcepts)
            if (x.id == row.id && (x.models & bit) != 0 && in_words(x.values, text))
                return *x.error != '\0' ? x.error : row.error;
    }
    return in_words(row.choices, text) ? nullptr : row.error;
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

bool read_number(const char* name, const char* text, FlagKind kind, FlagValue& value, int& code) {
    const char* end = text + std::strlen(text);
    if (kind == FlagKind::F64) {   // as --top-p reads its number: the whole word, finite
        char* stop = nullptr;
        const double real = std::strtod(text, &stop);
        if (stop != text && stop == end && std::isfinite(real)) {
            value.real = real;
            return true;
        }
        basalt::log::error("basalt", "%s needs a finite number", name);
        code = 2;
        return false;
    }
    // as --seed and the counts read theirs: decimal digits with an optional '-', the whole word, within the type
    bool ok = false;
    if (kind == FlagKind::Int) {
        int number = 0;
        const auto result = std::from_chars(text, end, number);
        ok = result.ec == std::errc{} && result.ptr == end;
        value.number = number;
    } else {
        long long number = 0;
        const auto result = std::from_chars(text, end, number);
        ok = result.ec == std::errc{} && result.ptr == end;
        value.number = number;
    }
    if (ok) return true;
    basalt::log::error("basalt", "%s needs an integer within range", name);
    code = 2;
    return false;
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
        if (!read_number(row.name, value.text, row.kind, value, code)) return false;
        const bool raised = arch == nullptr ? row.min_models != 0 : (row.min_models & model_bit(arch, std::strlen(arch))) != 0;
        if (raised) value.number = std::max(value.number, row.min);
        return true;
    }
    case FlagKind::F64:
        value.text = args.next(row.name);
        return read_number(row.name, value.text, row.kind, value, code);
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
        const char* refused = choice_refusal(row, arch, value.text);
        if (refused == nullptr) return true;
        std::string text = refused;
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
        const bool accepts = row == nullptr || (row->common ? (built & ~row->models) != 0 : (row->models & built) != 0);
        if (accepts) names.push_back(name.name);
    }
    return names;
}

}  // namespace basalt::model
