#pragma once

#include "basalt/model/adapter.hpp"

namespace basalt::model {

struct ImageBytes {
    const uint8_t* data = nullptr;
    size_t bytes = 0;
};

/// Try only the model-owned concurrent path. NotImplemented guarantees neither image was dispatched, so the caller can
/// preserve its established one-at-a-time timing and output side effects. An exception is indeterminate and must not retry.
inline Result try_encode_image_pair(ModelSession& session, ImageBytes first_in, ImageBytes second_in,
                                    ImageEncoding& first, ImageEncoding& second) noexcept {
    try {
        return session.encode_image_pair(first_in.data, first_in.bytes, second_in.data, second_in.bytes, first, second);
    } catch (...) {
        return {Status::Error, {}};
    }
}

inline Result encode_image_serial(ModelSession& session, ImageBytes input, ImageEncoding& output) {
    return session.encode_image(input.data, input.bytes, output.rows, output.n_rows, output.grid);
}

/// The declined-pair path. `finish` runs after each successful image, before the next starts, preserving writes, cache
/// insertion, timings and partial output when the second image fails. Model and callback exceptions keep stock propagation.
template <class Finish>
Result encode_image_pair_serial(ModelSession& session, ImageBytes first_in, ImageBytes second_in, Finish&& finish) {
    ImageEncoding first;
    Result r = encode_image_serial(session, first_in, first);
    if (!r.ok()) return r;
    if (!finish(0, std::move(first))) return {Status::Error, {}};
    ImageEncoding second;
    r = encode_image_serial(session, second_in, second);
    if (!r.ok()) return r;
    if (!finish(1, std::move(second))) return {Status::Error, {}};
    return {};
}

}  // namespace basalt::model
