// tests/program/pretok_tekken_test.cpp - the tekken pre-tokenizer on strings whose pieces the expression fixes (the expected
// piece ends come from Python's `regex` module running the expression of Nemotron 3's tokenizer.json).
#include "pretok_cased.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    struct Case {
        const char* text;
        std::vector<size_t> ends;
    };
    const Case cases[] = {
        {"Hello world", {5, 11}},
        {"HelloWorld camelCase", {5, 10, 16, 20}},
        {"I'm sure they'll do it; WE'VE won", {1, 3, 8, 13, 16, 19, 22, 23, 26, 29, 33}},
        {"12345 3.14159 x2", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16}},
        {"  leading\x0a\x0a  trailing  ", {1, 9, 11, 12, 21, 23}},
        {"a\x0d\x0a" "b", {1, 3, 4}},
        {"Gr\xc3\xbc\xc3\x9f" "e aus M\xc3\xbcnchen", {7, 11, 20}},
        {"\xce\x91\xce\x98\xce\x97\xce\x9d\xce\x91 \xce\x91\xce\xb8\xce\xae\xce\xbd\xce\xb1", {10, 21}},
        {"Hello\xd0\x9c\xd0\xb8\xd1\x80", {5, 11}},
        {"\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81", {6, 15, 18}},
        {"e\xcc\x81\xcc\x81 combining", {5, 15}},
        {"path/to/file.txt", {4, 7, 12, 16}},
        {"<|tag|> !!! ???", {2, 5, 7, 11, 15}},
        {"MixedCASE_and-dashes", {5, 9, 13, 20}},
        {"\xc2\xa0nbsp\xc2\xa0", {6, 8}},
        {"tabs\x09" "and\x09spaces   ", {4, 8, 15, 18}},
        {"D\xc5\xbe d\xc5\xbe D\xc5\xbd", {3, 7, 11}},
        {"\xc7\x85ungla", {7}},
        {"Ciao, com'\xc3\xa8 andata? Bene: 100%!", {4, 5, 9, 12, 19, 20, 25, 26, 27, 28, 29, 30, 32}},
        {"x=1;\x0a\x09if(y>2){return 42;}", {1, 2, 3, 5, 8, 10, 11, 12, 14, 20, 21, 22, 23, 25}},
    };
    int failures = 0;
    for (const Case& c : cases) {
        std::vector<size_t> ends;
        const std::string s(c.text);
        basalt::program::tokenizer::pretok_cased(s.data(), s.size(), ends, {false, false, true});
        if (ends != c.ends) {
            ++failures;
            std::printf("FAIL %s:", c.text);
            for (size_t e : ends) std::printf(" %zu", e);
            std::printf("\n");
        }
    }
    std::printf("pretok_tekken_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
