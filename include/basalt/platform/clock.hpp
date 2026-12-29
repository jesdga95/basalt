// include/basalt/platform/clock.hpp - std::chrono's clocks, durations and time points, without the calendar, the time zones
// and the formatting that <chrono> brings along since C++20: those pull in <format>, <sstream> and <locale> and cost every
// file that includes them more than its own code. libstdc++ keeps that core in <bits/chrono.h>, which <mutex> and
// <thread> use too, so it is included directly. MSVC's <__msvc_chrono.hpp> is not a complete core - it does not declare
// std::chrono::system_clock, the wall clock that wait_stats.hpp and trace_recorder.cpp read - so MSVC takes <chrono>
// itself instead of failing to compile. Every other library gets <chrono> too. tools/check_heavy_headers.py keeps
// <chrono> out of every other file.
#pragma once

#include <version>

#if defined(__GLIBCXX__) && __has_include(<bits/chrono.h>)
#include <bits/chrono.h>
#else
#include <chrono>
#endif
