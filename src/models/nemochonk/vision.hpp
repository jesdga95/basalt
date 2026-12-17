#pragma once

#include "nano.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::models::nemochonk {

// Raster order of 14x14 RGB patches, channel first inside each patch.
bool vision_patches(const uint8_t* data, size_t bytes, std::vector<uint16_t>& patches,
                    int& cols, int& rows, std::string& err);

class Vision {
public:
    bool stage(const core::FileRange& section, std::string& err);
    bool staged() const { return !weights_.empty(); }
    // Embeddings for the image and the breaks between rows. The template supplies [IMG_END].
    model::Result encode(const uint8_t* data, size_t bytes, Matrix embedding, std::vector<float>& rows,
                         int& n_rows, model::ImageGrid& grid) const;

private:
    std::vector<uint8_t> weights_;
};

}  // namespace basalt::models::nemochonk
