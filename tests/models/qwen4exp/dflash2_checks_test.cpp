// tests/models/qwen4exp/dflash2_checks_test.cpp - what the DFlash 2 loader accepts from a pack: a tensor's span (wrapping,
// negative, odd or outside the section is refused), the projection shapes it can round, the drafter shapes inside the
// planner's limits and those its section can hold (host only, no pack file).
#include "basalt/spec/dflash2_checks.hpp"

#include <cstdio>
#include <string>

using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static Json entry(const std::string& text) {
    Json j;
    std::string err;
    if (!parse_json(text.data(), text.size(), j, err)) std::printf("FAIL   parse %s: %s\n", text.c_str(), err.c_str());
    return j;
}

int main() {
    const uint64_t sec = 1 << 20;
    uint64_t off = 7;
    Json ok = entry("{\"offset\": 4096, \"bytes\": 8192}");
    check(dflash2_span(&ok, 8192, sec, off) && off == 4096, "a span inside the section");
    Json end = entry("{\"offset\": 1040384, \"bytes\": 8192}");
    check(dflash2_span(&end, 8192, sec, off), "a span ending at the section's end");
    Json past = entry("{\"offset\": 1040386, \"bytes\": 8192}");
    check(!dflash2_span(&past, 8192, sec, off), "a span past the section's end");
    Json wrap = entry("{\"offset\": 18446744073709543424, \"bytes\": 8192}");
    check(!dflash2_span(&wrap, 8192, sec, off), "an offset that wraps offset + bytes to 0");
    Json neg = entry("{\"offset\": -4096, \"bytes\": 8192}");
    check(!dflash2_span(&neg, 8192, sec, off), "a negative offset");
    Json odd = entry("{\"offset\": 4097, \"bytes\": 8192}");
    check(!dflash2_span(&odd, 8192, sec, off), "an odd offset (not a BF16 boundary)");
    Json frac = entry("{\"offset\": 4096.5, \"bytes\": 8192}");
    check(!dflash2_span(&frac, 8192, sec, off), "a fractional offset");
    Json size = entry("{\"offset\": 4096, \"bytes\": 8190}");
    check(!dflash2_span(&size, 8192, sec, off), "bytes other than the shape's");
    Json none = entry("{\"bytes\": 8192}");
    check(!dflash2_span(&none, 8192, sec, off) && !dflash2_span(nullptr, 8192, sec, off), "a missing offset or entry");

    // Qwen4's drafter: 5 layers, 16 x 128 heads, 2 kv heads, ff 6144, conv groups of 16, 5 taps: 150.4 MB of projections as NVFP4 planes
    const uint64_t qwen4 = 150405120;
    check(dflash2_shapes_fit(2048, 5, 16, 2, 128, 6144, 16, 5, qwen4), "the Qwen4 drafter's shapes in a section that holds them");
    check(!dflash2_shapes_fit(2048, 5, 16, 2, 128, 6144, 16, 5, qwen4 - 2), "the same shapes in a section 2 bytes short");
    check(!dflash2_shapes_fit(2048, 5, 1 << 30, 1 << 30, 128, 6144, 16, 5, 1ull << 40),
          "heads whose q, k and v rows overflow a tile count are refused by the section's size");
    check(!dflash2_shapes_fit(2048, 2147483647, 2147483647, 2147483647, 2147483647, 2147483647, 16, 5, UINT64_MAX - 1),
          "products past 64 bits saturate and are refused");
    check(!dflash2_shapes_fit(2048, 5, 0, 2, 128, 6144, 16, 5, qwen4) && !dflash2_shapes_fit(2048, 5, 16, 2, 128, 0, 16, 5, qwen4),
          "a zero head count or ff");
    check(!dflash2_shapes_fit(2048, 5, 16, 2, 128, 6144, 3, 5, qwen4), "convolution groups that do not divide the width");
    // target layers: an index whose next layer is in the model, checked before narrowing
    const auto layer = [](const char* v) { return entry(std::string("{\"l\": ") + v + "}").members["l"]; };
    check(dflash2_target_ok(layer("38"), 40) && !dflash2_target_ok(layer("39"), 40), "the last target is the next-to-last layer");
    check(!dflash2_target_ok(layer("-1"), 40) && !dflash2_target_ok(layer("2.0"), 40) && !dflash2_target_ok(layer("\"3\""), 40),
          "a negative, fractional or string target layer is refused");
    check(!dflash2_target_ok(layer("2147483647"), 40) && !dflash2_target_ok(layer("4294967297"), 40) &&
              !dflash2_target_ok(layer("18446744073709551615"), 40),
          "target layers at int's and uint64's edges are refused, not wrapped");
    check(!dflash2_target_ok(layer("0"), 1) && !dflash2_target_ok(layer("0"), 0), "a model without a next layer has no targets");

    // the limits hold whatever the section holds: shapes a huge section would hold, past the row limit
    check(dflash2_shapes_bounded(2048, 16, 2, 128, 6144, 16, 5, 256, 2048), "the Qwen4 drafter's shapes are inside the limits");
    check(dflash2_shapes_fit(2048, 1, 1 << 23, 1 << 23, 128, 6144, 16, 5, UINT64_MAX) &&
              !dflash2_shapes_bounded(2048, 1 << 23, 1 << 23, 128, 6144, 16, 5, 256, 2048),
          "heads past the row limit are refused even when a huge section would hold them");
    check(!dflash2_shapes_bounded(2048, 16, 2, 128, 6144, 16, 5, 256, 2147483647), "a window past the limit (its ring adds 64)");
    check(!dflash2_shapes_bounded(2048, 16, 2, 128, (1 << 20) + 1, 16, 5, 256, 2048) &&
              !dflash2_shapes_bounded(2048, 16, 2, 128, 6144, 16, 5, (1 << 20) + 1, 2048),
          "ff or the selector's rank past the row limit");
    check(!dflash2_shapes_bounded(2048, 16, 2, 128, 6144, 16, (1 << 13) + 1, 256, 2048), "taps whose fc K passes the K limit");
    check(!dflash2_shapes_bounded(2048, 16, 2, 128, 6144, 16, 5, 0, 2048), "a zero rank");

    // the record's own values: whole settings in int's range, a tensor's stored type and the bytes its values take
    bool ok1 = true, ok2 = true;
    const Json set = entry("{\"a\": -7, \"b\": 2147483648, \"c\": 1.0, \"q\": {\"type\": \"Q8_0\"}, \"n\": {}}");
    check(dflash2_int(set, "a", ok1) == -7 && ok1 && dflash2_int(set, "b", ok2) == 0 && !ok2, "a setting past int's range is refused");
    ok1 = ok2 = true;
    check(dflash2_int(set, "c", ok1) == 0 && !ok1 && dflash2_int(set, "none", ok2) == 0 && !ok2, "a fractional or missing setting is refused");
    check(dflash2_stored_type(set.get("q")) == "Q8_0" && dflash2_stored_type(set.get("n")) == "BF16" && dflash2_stored_type(nullptr) == "BF16",
          "a tensor's stored type, BF16 when its record names none");
    check(dflash2_stored_bytes("BF16", 6400) == 12800 && dflash2_stored_bytes("Q8_0", 6400) == 6800 &&
              dflash2_stored_bytes("NVFP4_PLANES", 6400) == 3600 && dflash2_stored_bytes("F32", 6400) == 0,
          "the bytes of 6400 values in each stored type, none for another");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
