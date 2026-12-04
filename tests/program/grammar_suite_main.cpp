#include "../common/suite_main.hpp"

int run_grammar_test();
int run_grammar_guard_test();
int run_grammar_schema_test();
int run_grammar_llama_parser_test();
int run_grammar_llama_state_test();
int run_grammar_llama_accept_test();
int run_grammar_llama_schema_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("grammar", {
        {"grammar", run_grammar_test},
        {"grammar_guard", run_grammar_guard_test},
        {"grammar_schema", run_grammar_schema_test},
        {"llama_parser", run_grammar_llama_parser_test},
        {"llama_state", run_grammar_llama_state_test},
        {"llama_accept", run_grammar_llama_accept_test},
        {"llama_schema", run_grammar_llama_schema_test},
    }, argc, argv);
}
