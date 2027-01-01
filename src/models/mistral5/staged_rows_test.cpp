// src/models/mistral5/staged_rows_test.cpp - a staging slot's rows on their way to a card: a refused copy records nothing and
// stops the caller, and a copy whose end could not be recorded has ended before the caller goes on (CPU only).
#include "models/mistral5/staged_rows.hpp"

#include <cstdio>
#include <string>

namespace {
using basalt::models::mistral5::stage_rows;

int failures = 0;
void expect(const std::string& got, const std::string& want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %s, want %s\n", what, got.c_str(), want.c_str());
        ++failures;
    }
}

// The calls made, in order, when the copy returns `copy` and the record returns `record`; then the result.
std::string run(int copy, int record) {
    std::string calls;
    const int e = stage_rows([&] { calls += 'c'; return copy; }, [&] { calls += 'r'; return record; }, [&] { calls += 'w'; });
    return calls + std::to_string(e);
}
}  // namespace

int main() {
    expect(run(0, 0), "cr0", "a copy the card took is recorded, and nothing waits");
    expect(run(2, 0), "c2", "a refused copy records nothing and returns its code");
    expect(run(0, 3), "crw3", "a copy whose end was not recorded is waited for before its code returns");
    if (failures) return 1;
    std::puts("mistral5_staged_rows_test: all passed");
    return 0;
}
