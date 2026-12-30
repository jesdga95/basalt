#pragma once

#include "basalt/vision/preprocess.hpp"

namespace basalt::vision::amd {

// Decode one bounded JPEG packet. Success requires an actual hardware frame.
// Callers retain the ordinary image loader for unsupported streams and devices.
bool decode_jpeg(const std::vector<uint8_t>& data, Image& out);

}  // namespace basalt::vision::amd
