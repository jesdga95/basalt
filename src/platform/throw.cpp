// src/platform/throw.cpp - standard exceptions with a printf-style message (throw.hpp).
#include "basalt/throw.hpp"

#include "basalt/log_text.hpp"

#include <cstdarg>
#include <stdexcept>
#include <string>

namespace basalt {

void throw_runtime(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    const std::string text = log::format_v(fmt, ap);
    va_end(ap);
    throw std::runtime_error(text);
}

void throw_invalid(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    const std::string text = log::format_v(fmt, ap);
    va_end(ap);
    throw std::invalid_argument(text);
}

}  // namespace basalt
