// src/platform/log.cpp - the engine's log lines (log.hpp, log_text.hpp): built whole, written to stderr with one call.
#include "basalt/log_text.hpp"

#include <utility>

namespace basalt::log {
namespace {

void write_all(const std::string& s) {
    std::fwrite(s.data(), 1, s.size(), stderr);
    std::fflush(stderr);
}

}  // namespace

std::string format_v(const char* fmt, std::va_list ap) {
    std::va_list again;
    va_copy(again, ap);
    char stack_buf[512];
    const int n = std::vsnprintf(stack_buf, sizeof stack_buf, fmt, ap);
    std::string out;
    if (n < 0) {
        out = fmt;
    } else if ((size_t) n < sizeof stack_buf) {
        out.assign(stack_buf, (size_t) n);
    } else {
        out.resize((size_t) n + 1);
        std::vsnprintf(&out[0], out.size(), fmt, again);
        out.resize((size_t) n);
    }
    va_end(again);
    return out;
}

std::string line(Level level, const char* tag, const std::string& text) {
    std::string out = tag;
    out += level == Level::warning ? ": warning: " : level == Level::error ? ": error: " : ": ";
    return out + text;
}

std::string render_v(Level level, const char* tag, const char* fmt, std::va_list ap) {
    return line(level, tag, format_v(fmt, ap)) + "\n";
}

std::string render(Level level, const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    std::string out = render_v(level, tag, fmt, ap);
    va_end(ap);
    return out;
}

namespace {

void emit_v(Level level, const char* tag, const char* fmt, std::va_list ap) {
    write_all(render_v(level, tag, fmt, ap));
}

}  // namespace

void info(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_v(Level::info, tag, fmt, ap);
    va_end(ap);
}

void warn(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_v(Level::warning, tag, fmt, ap);
    va_end(ap);
}

void error(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_v(Level::error, tag, fmt, ap);
    va_end(ap);
}

void raw(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    write_all(format_v(fmt, ap));
    va_end(ap);
}

void raw_text(const std::string& text) { write_all(text); }

bool parse(const std::string& line, Parsed& out) {
    if (line.compare(0, 6, "basalt") != 0) return false;
    for (const char* legacy : {"basalt error: ", "basalt warning: "}) {
        const std::string head = legacy;
        if (line.compare(0, head.size(), head) == 0) {
            out = {head[7] == 'e' ? Level::error : Level::warning, "basalt", line.substr(head.size())};
            return true;
        }
    }
    const size_t colon = line.find(": ");
    if (colon == std::string::npos) return false;
    for (size_t i = 6; i < colon; ++i) {
        const char c = line[i];
        const bool word = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        if (!word && c != ' ' && c != '-') return false;
    }
    std::string rest = line.substr(colon + 2);
    out.level = Level::info;
    out.tag = line.substr(0, colon);
    for (const auto& m : {std::make_pair("warning: ", Level::warning), std::make_pair("error: ", Level::error)}) {
        const std::string marker = m.first;
        if (rest.compare(0, marker.size(), marker) == 0) {
            out.level = m.second;
            rest.erase(0, marker.size());
            break;
        }
    }
    out.text = rest;
    return true;
}

}  // namespace basalt::log
