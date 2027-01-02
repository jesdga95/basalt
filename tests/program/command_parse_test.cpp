// tests/program/command_parse_test.cpp - unit tests for BGEN/SGEN option and GENT handle parsing (command_parse.hpp).
#include "command_parse.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::program::serve::parse_gent_ref;
using basalt::program::serve::take_bgen_more_option;

static void check_gent(const char* tail, bool want_ok, uint64_t want_seq = 0) {
    uint64_t seq = 999;
    const bool ok = parse_gent_ref(tail, seq);
    CHECK(ok == want_ok);
    if (want_ok) CHECK(seq == want_seq);
    else CHECK(seq == 999);
}

static void check_more(std::string line, size_t body, bool want_more, const std::string& want_line) {
    const bool more = take_bgen_more_option(line, body);
    CHECK(more == want_more);
    CHECK(line == want_line);
}

int main() {
    // parse_gent_ref: valid final whole space-delimited @<seq> tokens
    check_gent(" @7", true, 7);
    check_gent(" @7   ", true, 7);
    check_gent(" 4 @7", true, 7);
    check_gent(" 4 unknown=a=b temperature=0 @42", true, 42);
    check_gent(" /tmp/emb.bin @7", true, 7);
    check_gent(" grammar=foo@7 @8", true, 8);
    check_gent(" @18446744073709551615", true, UINT64_MAX);
    // parse_gent_ref: rejected non-handles, path substrings, option values, malformed tokens, overflow
    check_gent(nullptr, false);
    check_gent("", false);
    check_gent("   ", false);
    check_gent("@7", false);
    check_gent(" @", false);
    check_gent(" @0", false);
    check_gent(" @+7", false);
    check_gent(" @-7", false);
    check_gent(" @0x7", false);
    check_gent(" @ 7", false);
    check_gent(" @7extra", false);
    check_gent(" @7,8", false);
    check_gent(" @7/emb.bin", false);
    check_gent(" foo@7", false);
    check_gent(" grammar=foo@7", false);
    check_gent(" grammar=foo@7 11,12,13", false);
    check_gent(" /tmp/dir@7/emb.bin 11,12,13", false);
    check_gent(" /tmp/dir @7/emb.bin 11,12,13", false);
    check_gent(" /tmp/dir @7 11,12,13", false);
    check_gent(" /tmp/dir/@7", false);
    check_gent(" 4 /tmp/dir/@7", false);
    check_gent(" 4 /tmp/dir@7", false);
    check_gent(" /tmp/dir\t@7", false);
    check_gent(" @18446744073709551616", false);
    check_gent(" @7 11,12,13", false);
    check_gent(" 11,12\0 @7", false);

    // take_bgen_more_option: exact option token matching before the payload/path
    check_more("BGEN 0 4 unknown=a=b more=1 temperature=0 11,12,13", 8, true,
               "BGEN 0 4 unknown=a=b temperature=0 11,12,13");
    check_more("BGEN 0 4 more=1 11,12,13", 8, true, "BGEN 0 4 11,12,13");
    check_more("BGEN 0 4 more=1", 8, true, "BGEN 0 4");
    check_more("BGEN 0 4 more=1 more=1 11,12,13", 8, true, "BGEN 0 4 11,12,13");
    check_more("BGEN 0 4 grammar=foo=bar more=1 11,12,13", 8, true, "BGEN 0 4 grammar=foo=bar 11,12,13");
    check_more("BGEN 0 4 grammar=a;more=1 more=1 11,12,13", 8, true, "BGEN 0 4 grammar=a;more=1 11,12,13");
    check_more("BGENI 0 4 more=1 /dir/a more=1/emb.bin 11,12,13", 9, true,
               "BGENI 0 4 /dir/a more=1/emb.bin 11,12,13");
    check_more("BGEN 0 4  more=1  11,12,13", 8, true, "BGEN 0 4   11,12,13");
    check_more(std::string("BGEN 0 4 more=1\0more=1 11,12", 28), 8, true, "BGEN 0 4");

    // take_bgen_more_option: must not match substrings, later tokens, or content past NUL
    check_more("BGEN 0 4 more=10 11,12,13", 8, false, "BGEN 0 4 more=10 11,12,13");
    check_more("BGEN 0 4 more=0 11,12,13", 8, false, "BGEN 0 4 more=0 11,12,13");
    check_more("BGEN 0 4 xmore=1 11,12,13", 8, false, "BGEN 0 4 xmore=1 11,12,13");
    check_more("BGEN 0 4 more=1x 11,12,13", 8, false, "BGEN 0 4 more=1x 11,12,13");
    check_more("BGEN 0 4 grammar=more=1 11,12,13", 8, false, "BGEN 0 4 grammar=more=1 11,12,13");
    check_more("BGEN 0 4 grammar=a;more=1 11,12,13", 8, false, "BGEN 0 4 grammar=a;more=1 11,12,13");
    check_more("BGEN 0 4 grammar=foo\tmore=1 11,12,13", 8, false, "BGEN 0 4 grammar=foo\tmore=1 11,12,13");
    check_more("BGEN 0 4more=1 11,12,13", 8, false, "BGEN 0 4more=1 11,12,13");
    check_more("BGEN 0 4\tmore=1 11,12,13", 8, false, "BGEN 0 4\tmore=1 11,12,13");
    check_more("BGEN 0 4 =x more=1 11,12,13", 8, false, "BGEN 0 4 =x more=1 11,12,13");
    check_more("BGENI 0 4 /dir/a more=1/emb.bin 11,12,13", 9, false,
               "BGENI 0 4 /dir/a more=1/emb.bin 11,12,13");
    check_more("BGENI 0 4 /dir/a more=1 11,12,13", 9, false, "BGENI 0 4 /dir/a more=1 11,12,13");
    check_more("BGENI 0 4 /dir/emb.bin more=1 11,12,13", 9, false, "BGENI 0 4 /dir/emb.bin more=1 11,12,13");
    check_more("BGEN 0 4 11,12,13 more=1", 8, false, "BGEN 0 4 11,12,13 more=1");
    check_more("BGEN 0 4 @7 more=1", 8, false, "BGEN 0 4 @7 more=1");
    check_more("BGEN 0 4 #7 more=1", 8, false, "BGEN 0 4 #7 more=1");
    check_more("BGEN 0 4", 8, false, "BGEN 0 4");
    check_more("BGEN 0 4   ", 8, false, "BGEN 0 4   ");
    check_more("BGEN 0 4", 20, false, "BGEN 0 4");
    check_more(std::string("BGEN 1 3 21,22") + '\0' + " more=1 23", 8, false, "BGEN 1 3 21,22");

    if (g_fail) return 1;
    std::printf("command_parse_test: all passed\n");
    return 0;
}
