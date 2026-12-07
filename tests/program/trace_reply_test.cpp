// tests/program/trace_reply_test.cpp - the TRACE command's reply line (trace_reply.hpp): every state of the
// outstanding dump against the recorder's result - refused (busy), refused (recorder off), answered with the
// dump's path, answered with its error, still waiting (no line), the wait used up, and a result that cannot
// come anymore (gone).
#include "trace_reply.hpp"

#include <cstdio>
#include <string>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::program::serve::trace_reply_line;

int main() {
    CHECK(trace_reply_line(0, false, "", "", false).empty());   // nothing outstanding: nothing to say
    CHECK(trace_reply_line(0, true, "/d/a.json", "", false).empty());
    CHECK(trace_reply_line(0, false, "", "", true).empty());
    CHECK(trace_reply_line(2, false, "", "", false) == "TRACE ERR a dump is being written");
    CHECK(trace_reply_line(3, false, "", "", false) == "TRACE ERR the flight recorder is off (--trace-ring)");
    CHECK(trace_reply_line(1, false, "", "", false).empty());   // the dump is still being written: no line yet
    CHECK(trace_reply_line(1, true, "/d/basalt-trace-1-2-3-command.json", "", false) ==
          "TRACE path=/d/basalt-trace-1-2-3-command.json");
    CHECK(trace_reply_line(1, true, "", "cannot open /d for writing", false) ==
          "TRACE ERR cannot open /d for writing");
    CHECK(trace_reply_line(1, false, "", "", true) == "TRACE ERR the dump did not finish");
    // a refused TRACE never answers with a path: the refusal's text wins over any result that came meanwhile
    CHECK(trace_reply_line(2, true, "/d/x.json", "", true) == "TRACE ERR a dump is being written");
    CHECK(trace_reply_line(3, true, "/d/x.json", "", true) == "TRACE ERR the flight recorder is off (--trace-ring)");
    // an error and a path never arrive together; the error is what the line says when it is there
    CHECK(trace_reply_line(1, true, "/d/x.json", "writing the dump failed", false) ==
          "TRACE ERR writing the dump failed");
    // a result that cannot come anymore is answered at once, and a result in hand still wins over it
    CHECK(trace_reply_line(1, false, "", "", false, true) == "TRACE ERR the dump's result is gone");
    CHECK(trace_reply_line(1, false, "", "", true, true) == "TRACE ERR the dump's result is gone");
    CHECK(trace_reply_line(1, true, "/d/x.json", "", false, true) == "TRACE path=/d/x.json");
    if (g_fail) return 1;
    std::printf("trace_reply_test: all passed\n");
    return 0;
}
