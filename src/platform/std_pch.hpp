// src/platform/std_pch.hpp - the headers cmake/precompiled_header.cmake parses once for all C++ sources: the parts of the
// standard library most of them use, and the CUDA runtime's declarations. Nothing includes this file and no source may
// rely on it: a build with a compiler launcher, and every CI build, compiles without it. Project headers stay out (an
// edit to one would rebuild everything), and so do <chrono> (platform/clock.hpp), <regex>, <random> and <immintrin.h>:
// each of them costs every file more to load than the few that need it save.
#pragma once

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
