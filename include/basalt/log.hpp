// include/basalt/log.hpp - the engine's one way to write a log line to stderr.
//
// Every line carries its level, so the server and the terminal read it from the line and never guess from words:
//
//     info:     <tag>: <text>
//     warning:  <tag>: warning: <text>
//     error:    <tag>: error: <text>
//
// `tag` is the line's source, "basalt <area>" ("basalt generate", "basalt load"). The format is printf's; the line
// is built whole and written with one call, so lines from different threads do not interleave. `raw` writes text
// as given (tables, progress redraws) and counts as info. tools/check_stderr_logging.sh keeps every other write to
// stderr out of the engine sources. The same lines as strings, and read back, are in log_text.hpp; this header reaches
// nearly every file, .cu files included, and stays free of the standard library.
#pragma once

#include <cstdio>

#include "basalt/platform/format_check.hpp"

namespace basalt::log {

void info(const char* tag, const char* fmt, ...) BASALT_PRINTF_FORMAT(2, 3);
void warn(const char* tag, const char* fmt, ...) BASALT_PRINTF_FORMAT(2, 3);
void error(const char* tag, const char* fmt, ...) BASALT_PRINTF_FORMAT(2, 3);
void raw(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);

/// The stream for diagnostic dumpers that take a FILE* and print their own unprefixed lines.
inline std::FILE* stream() { return stderr; }

}  // namespace basalt::log
