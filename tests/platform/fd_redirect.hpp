// tests/platform/fd_redirect.hpp - raw file-descriptor duplication for a test that captures a stdio stream by
// redirecting its descriptor onto a temp file.  dup/dup2/fileno/close are the only way to duplicate a descriptor on
// each OS and each name is one the platform-boundary check looks for, so the calls live here, under tests/platform/,
// which tools/check_platform_boundary.sh excludes.  A portable tests/core test captures stderr with std::freopen
// instead (tests/core/load_progress_test.cpp); this helper is for a test that must read the captured stream back more
// than once and put the original descriptor back, which freopen cannot do while the stream still holds the file.
#pragma once

#include <cstdio>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace basalt {
namespace test {

inline int fd_dup(int fd) {
#ifdef _WIN32
    return _dup(fd);
#else
    return dup(fd);
#endif
}

inline int fd_dup2(int old_fd, int new_fd) {
#ifdef _WIN32
    return _dup2(old_fd, new_fd);
#else
    return dup2(old_fd, new_fd);
#endif
}

inline int fd_fileno(std::FILE* stream) {
#ifdef _WIN32
    return _fileno(stream);
#else
    return fileno(stream);
#endif
}

inline int fd_close(int fd) {
#ifdef _WIN32
    return _close(fd);
#else
    return close(fd);
#endif
}

}  // namespace test
}  // namespace basalt
