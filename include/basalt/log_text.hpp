// include/basalt/log_text.hpp - the engine's log lines (log.hpp) as strings, and read back from text.
#pragma once

#include <cstdarg>
#include <string>

#include "basalt/log.hpp"

namespace basalt::log {

enum class Level { info, warning, error };

/// printf into a string.
std::string format_v(const char* fmt, std::va_list ap);

/// The line `<tag>: [warning: |error: ]<text>` without its newline.
std::string line(Level level, const char* tag, const std::string& text);

/// The line `info`, `warn` and `error` write, with its newline.
std::string render_v(Level level, const char* tag, const char* fmt, std::va_list ap);
std::string render(Level level, const char* tag, const char* fmt, ...) BASALT_PRINTF_FORMAT(3, 4);

/// Writes `text` as given (no tag, no newline added).
void raw_text(const std::string& text);

/// A log line read back: its tag, level and text. Older engines wrote "basalt error: <text>" and
/// "basalt warning: <text>"; both read as a line of tag "basalt". False for a line that is not an engine log line.
struct Parsed {
    Level level = Level::info;
    std::string tag;
    std::string text;
};

bool parse(const std::string& line, Parsed& out);

}  // namespace basalt::log
