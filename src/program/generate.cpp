// src/program/generate.cpp - the generate driver: it composes the components into a token.
//
//     embed_row(token)  ->  48 captured layer graphs (the CPU expert pool behind the doorbell)  ->
//     lm_head(R)        ->  sample        ->  embed_row(next)  ->  ...
//
// There is no tokenizer here: the prompt arrives as ids via `--tokens`, so a logit comparison against a reference runs
// on the same ids on both sides.

#include "basalt/core/start_refusal.hpp"
#include "generate/run.hpp"
#include "basalt/core/pin_calibration.hpp"
#include <charconv>
#include <string_view>

int main(int argc, char** argv) {
    // Private server handshake. Strip it before regular CLI parsing and never forward it to a model.
    if (argc >= 4 && std::string_view(argv[1]) == "--internal-pin-calibration" &&
        std::string_view(argv[3]) == "--serve") {
        auto& pin = basalt::core::pin_calibration;
        std::string_view value(argv[2]);
        if (value == "probe" || value == "probe-small") {
            pin.measuring = true;
            pin.bulk_start = value == "probe";
        } else if (value.starts_with("refine-")) {
            pin.measuring = true;
            pin.bulk_start = false;
            const auto end = value.data() + value.size();
            const auto layer = std::from_chars(value.data() + 7, end, pin.refine_layer);
            if (layer.ec != std::errc{} || pin.refine_layer == UINT64_MAX) return 2;
            if (layer.ptr != end) {
                if (*layer.ptr != ':') return 2;
                const auto bytes = std::from_chars(layer.ptr + 1, end, pin.refine_start_bytes);
                if (bytes.ec != std::errc{} || bytes.ptr != end) return 2;
            }
        } else {
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, pin.peak);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return 2;
            pin.calibrated = true;
        }
        argv[2] = argv[0];
        argv += 2;
        argc -= 2;
    }
    return basalt::core::start_exit_code(basalt::program::generate::run(argc, argv));
}
