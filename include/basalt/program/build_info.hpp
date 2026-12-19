// include/basalt/program/build_info.hpp - the build identification every program prints at startup.
#pragma once

#include "basalt/log.hpp"
#include "basalt_version.h"

#include <cstdio>
#include <string>

namespace basalt::program {

/// The startup banner on stderr: "[<prefix>]Basalt v<version>[-dev] (<commit>[-dirty])".
inline void print_build_banner(const char* prefix = "") {
    basalt::log::raw_text(std::string(prefix) + BASALT_BUILD_ID + "\n");
}

/// `basalt --version`: the same build identification on stdout.
inline int print_build_version() {
    std::printf("%s\n", BASALT_BUILD_ID);
    std::fflush(stdout);
    return 0;
}

}  // namespace basalt::program
