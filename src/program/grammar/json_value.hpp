// src/program/grammar/json_value.hpp - a small ordered JSON value for reading schemas (member order is kept; the
// engine's own Json sorts members and keeps only the head of an array).
#pragma once

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace basalt::program::grammar {

struct Member;

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    std::string s;                                          ///< String text, or the Number's source text
    std::vector<JsonValue> items;                           ///< Array
    std::vector<Member> members;                            ///< Object, in source order

    bool is(Type t) const { return type == t; }
    const JsonValue* get(const std::string& key) const;
    bool contains(const std::string& key) const { return get(key) != nullptr; }
    /// Replaces the member, or appends it.
    void set(const std::string& key, JsonValue v);
    /// A number written without a fraction or an exponent.
    bool is_integer() const;
    /// Strict 64-bit signed integer parse: checks errno == 0 and full string consumption.
    bool parse_int64(int64_t& out) const;
    int64_t as_int() const { return (int64_t) std::strtoll(s.c_str(), nullptr, 10); }
    double as_double() const { return std::strtod(s.c_str(), nullptr); }
    bool is_true() const { return type == Type::Bool && b; }
    /// Compact JSON text, as a grammar constant for this value (numbers are written back the way a JSON library
    /// prints them: integers as integers, others in the shortest form that reads back the same).
    std::string dump() const;
    std::string number_text() const;
    static std::string quote(const std::string& in);
};

// One object member. A named aggregate, not std::pair<std::string, JsonValue>: libstdc++'s constrained
// pair default constructor evaluates __is_implicitly_default_constructible<JsonValue> (so JsonValue{}
// and its destructor, which destroys this very vector) while pair is still being defined, a cycle clang
// rejects. An aggregate has no constrained constructor to evaluate.
struct Member {
    std::string first;
    JsonValue second;
};

inline const JsonValue* JsonValue::get(const std::string& key) const {
    for (const auto& m : members) if (m.first == key) return &m.second;
    return nullptr;
}

inline void JsonValue::set(const std::string& key, JsonValue v) {
    for (auto& m : members) {
        if (m.first == key) { m.second = std::move(v); return; }
    }
    members.emplace_back(key, std::move(v));
}

class JsonReader {
public:
    static bool parse(const std::string& text, JsonValue& out, std::string& err);

private:
    JsonReader(const char* b, const char* e) : p(b), end(e), begin(b) {}
    const char* p;
    const char* end;
    const char* begin;
    std::string err;

    bool fail(const char* m) { err = std::string(m) + " at byte " + std::to_string((size_t) (p - begin)); return false; }
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool lit(const char* w);
    static void utf8(std::string& o, uint32_t c);
    bool hex4(uint32_t& v);
    bool str(std::string& o);
    bool value(JsonValue& v, int depth);
};

}  // namespace basalt::program::grammar
