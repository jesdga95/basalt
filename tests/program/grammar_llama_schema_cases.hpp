// tests/program/grammar_llama_schema_cases.hpp - the test case type of grammar_llama_schema_test and its case lists.
#pragma once

#ifdef NDEBUG
#undef NDEBUG
#endif

#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"
#include "schema_internal.hpp"

#include <cassert>
#include <cstdio>
#include <functional>
#include <regex>
#include <stdexcept>
#include <string>

namespace grammar_llama_schema_test {
using namespace basalt::program::grammar;

inline std::string trim(const std::string & source) {
    std::string s(source);
    s.erase(0,s.find_first_not_of(" \n\r\t"));
    s.erase(s.find_last_not_of(" \n\r\t")+1);
    return std::regex_replace(s, std::regex("(^|\n)[ \t]+"), "$1");
}

enum TestCaseStatus {
    SUCCESS,
    FAILURE
};

struct TestCase {
    TestCaseStatus expected_status;
    std::string name;
    std::string schema;
    std::string expected_grammar;

    void _print_failure_header() const {
        fprintf(stderr, "#\n# Test '%s' failed.\n#\n%s\n", name.c_str(), schema.c_str());
    }
    void verify(const std::string & actual_grammar) const {
        if (trim(actual_grammar) != trim(expected_grammar)) {
            _print_failure_header();
            fprintf(stderr, "# EXPECTED:\n%s\n# ACTUAL:\n%s\n", expected_grammar.c_str(), actual_grammar.c_str());
            assert(false);
        }
    }
    void verify_expectation_parseable() const {
        std::string err;
        auto g = Grammar::parse(expected_grammar, err);
        if (!g) {
            _print_failure_header();
            fprintf(stderr, "# GRAMMAR ERROR: %s\n", err.c_str());
            assert(false);
        }
    }
    void verify_status(TestCaseStatus status) const {
        if (status != expected_status) {
            _print_failure_header();
            fprintf(stderr, "# EXPECTED STATUS: %s\n", expected_status == SUCCESS ? "SUCCESS" : "FAILURE");
            fprintf(stderr, "# ACTUAL STATUS: %s\n", status == SUCCESS ? "SUCCESS" : "FAILURE");
            assert(false);
        }
    }
};

void llama_schema_cases_a(const std::function<void(const TestCase &)> & test);
void llama_schema_cases_b(const std::function<void(const TestCase &)> & test);
void llama_schema_cases_c(const std::function<void(const TestCase &)> & test);
}  // namespace grammar_llama_schema_test
