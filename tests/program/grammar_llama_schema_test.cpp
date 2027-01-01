// tests/program/grammar_llama_schema_test.cpp - llama.cpp's tests/test-json-schema-to-grammar.cpp run against Basalt's
// schema converter: every case's grammar text must equal llama.cpp's expected text (up to the whitespace its own
// trim() ignores), except the cases marked as intentional divergences (JSON-escape-aware pattern strings).
// Cases are copied from llama.cpp (MIT, see THIRD_PARTY_LICENSES).
#include "grammar_llama_schema_cases.hpp"

using namespace grammar_llama_schema_test;

static int g_cases = 0;

static void test_all(const std::string & title, std::function<void(const TestCase &)> runner) {
    fprintf(stderr, "#\n# %s\n#\n", title.c_str());
    auto test = [&](const TestCase & tc) {
        fprintf(stderr, "- %s%s\n", tc.name.c_str(), tc.expected_status == FAILURE ? " (failure expected)" : "");
        runner(tc);
        ++g_cases;
    };

    llama_schema_cases_a(test);
    llama_schema_cases_b(test);
    llama_schema_cases_c(test);
}

int run_grammar_llama_schema_test() {
    test_all("JSON schema conversion", [](const TestCase & tc) {
        std::string err;
        std::string grammar = json_schema_to_gbnf(tc.schema, err);
        if (err.empty()) {
            tc.verify(grammar);
            tc.verify_status(SUCCESS);
        } else {
            fprintf(stderr, "Error: %s\n", err.c_str());
            tc.verify_status(FAILURE);
        }
    });
    const int n_schema = g_cases;

    // a document built up front gives the same grammar as the JSON, recursion included
    {
        fprintf(stderr, "- parsed document\n");
        const char * text = R"""({
            "$ref": "#/$defs/node",
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/node"}, "leaf": {}},
                    "additionalProperties": false
                }
            }
        })""";
        JsonValue schema;
        std::string err;
        assert(JsonReader::parse(text, schema, err));
        std::string direct = json_schema_to_gbnf(text, err);
        assert(!direct.empty());
        assert(schema_document_to_gbnf(build_schema_document(schema)) == direct);
        ++g_cases;
    }

    // a property node carries its $ref target, so its grammar names the ref rule
    {
        fprintf(stderr, "- sub-schema $ref\n");
        JsonValue parameters;
        std::string err;
        assert(JsonReader::parse(R"""({
            "type": "object",
            "properties": {"item": {"$ref": "#/$defs/item"}},
            "$defs": {
                "item": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        })""", parameters, err));
        TestCase tc {
            SUCCESS,
            "sub-schema $ref",
            "",
            R"""(
                char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})
                ref-defs-item ::= "{" space ref-defs-item-a-kv space "}"
                ref-defs-item-a-kv ::= "\"a\"" space ":" space string
                root ::= ref-defs-item
                space ::= | " " | "\n"{1,2} [ \t]{0,20}
                string ::= "\"" char* "\""
            )""",
        };
        SchemaDocument doc = build_schema_document(parameters);
        SchemaConverter converter;
        converter.add_schema("root", *doc.root->properties.at(0).schema);
        converter.check_errors();
        tc.verify(converter.format_grammar());
        ++g_cases;
    }

    test_all("Check the expectations parse", [](const TestCase & tc) {
        if (tc.expected_status == SUCCESS) {
            tc.verify_expectation_parseable();
        }
    });
    std::printf("grammar_llama_schema_test: %d schema cases and %d checks passed\n", n_schema, g_cases - n_schema);
    return 0;
}
