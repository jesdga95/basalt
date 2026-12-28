// include/basalt/platform/clock.hpp - std::chrono's clocks, durations and time points, without the calendar, the time zones
// and the formatting that <chrono> brings along since C++20: those pull in <format>, <sstream> and <locale> and cost every
// file that includes them more than its own code. Both standard libraries keep the core in a header of its own, which
// <mutex> and <thread> use too; another library gets <chrono> itself. tools/check_heavy_headers.py keeps <chrono> out of
// every other file. The literals (2ms) are not in it: MSVC keeps them in <chrono>.
#pragma once

#include <version>

#if defined(__GLIBCXX__) && __has_include(<bits/chrono.h>)
#include <bits/chrono.h>
#elif defined(_MSC_VER) && __has_include(<__msvc_chrono.hpp>)
#include <__msvc_chrono.hpp>
#else
#include <chrono>
#endif
