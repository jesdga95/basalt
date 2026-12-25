// tests/program/grammar_schema_fixture.hpp - what the split grammar_schema_test translation units share.
#pragma once

#include "tool_form_fixture.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/schema.hpp"

#include <cstdio>
#include <string>

namespace grammar_schema_test {
using namespace basalt::program::grammar;

inline int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

inline std::shared_ptr<const Grammar> build(const std::string& schema) {
    std::string err;
    std::string gbnf = json_schema_to_gbnf(schema, err);
    if (gbnf.empty()) { std::printf("schema error: %s\n", err.c_str()); return nullptr; }
    auto g = Grammar::parse(gbnf, err);
    if (!g) std::printf("grammar error: %s\n--- grammar ---\n%s\n", err.c_str(), gbnf.c_str());
    return g;
}
inline bool ok(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return s.accepting();
}
inline bool pre(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return true;
}

inline bool call_ok(const std::shared_ptr<const Grammar>& g, const std::string& t) { return ok(g, t); }

void test_json_args();
void test_ernie55_tool_form();
void test_shared_block_tool_form();
void test_message_per_call_form();
void test_answer_header_form();
void test_open_parameters();
void test_empty_invoke_close();
void test_optional_after_undeclared();
void test_unordered_nested_objects();
void test_required_key_order();
void test_mixed_union_and_param_close_exclusion();
void test_strict_keeps_required_enum();
void test_required_text_or_object();
void test_pattern_shorthand_classes();
}  // namespace grammar_schema_test
