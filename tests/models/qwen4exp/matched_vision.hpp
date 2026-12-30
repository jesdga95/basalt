#pragma once

#include "basalt/log.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/mrope_positions.hpp"

#include "vision/amd/encoder.hpp"
#include "vision/amd/jpeg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace basalt::models::qwen4exp::matched {

// One still image per prompt. The expanded pad IDs remain visible to PLE.
struct Picture {
    static constexpr int32_t pad = 248056;
    static constexpr int32_t width = 2048;
    static constexpr int32_t embeddings_magic = 0x31455653;  // SVE1
    static constexpr int32_t media_magic = 0x31495653;       // SVI1

    struct Encoded {
        int32_t nx, ny;
        std::vector<float> rows;

        size_t count() const { return rows.size() / width; }

        void write(const std::string& path) const {
            const int32_t header[] = {embeddings_magic, int32_t(count()), nx, ny, width};
            std::ofstream output(path, std::ios::binary);
            output.write(reinterpret_cast<const char*>(header), sizeof(header));
            output.write(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(float));
            output.close();
            if (!output) throw std::runtime_error("image embeddings write failed");
        }
    };

    std::vector<float> rows;
    std::vector<int32_t> positions;
    size_t start = 0;

    const int32_t* rotary(size_t cell) const {
        return positions.empty() ? nullptr : positions.data() + 3 * cell;
    }

    template<class Encode>
    static Encoded project(const std::string& projector, const std::string& path, size_t max_rows,
                           Encode encode, bool verify_decode = false) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto bytes = file.tellg();
        if (bytes <= 0 || bytes > 32 * 1024 * 1024) throw std::invalid_argument("invalid image size");
        std::vector<uint8_t> data(static_cast<size_t>(bytes));
        if (!file.seekg(0).read(reinterpret_cast<char*>(data.data()), bytes))
            throw std::runtime_error("image read failed");
        std::string error;
        vision::Image input;
        bool hardware = false;
#ifdef ANDESITE_VAAPI_JPEG
        hardware = vision::amd::decode_jpeg(data, input);
#endif
        if (!hardware && !vision::decode_image(data.data(), data.size(), input, error))
            throw std::runtime_error(error);
        if (verify_decode) {
            std::printf("image decoder %s %dx%d\n", hardware ? "VAAPI" : "CPU", input.w, input.h);
            if (hardware) {
                vision::Image cpu;
                if (!vision::decode_image(data.data(), data.size(), cpu, error) ||
                    cpu.w != input.w || cpu.h != input.h)
                    throw std::runtime_error("image decoder dimensions disagree");
                double sum = 0;
                int peak = 0;
                for (size_t i = 0; i < cpu.rgb.size(); ++i) {
                    const int diff = std::abs(int(cpu.rgb[i]) - input.rgb[i]);
                    peak = std::max(peak, diff);
                    sum += diff;
                }
                std::printf("RGB max %d mean %.5f\n", peak, sum / cpu.rgb.size());
                if (sum / cpu.rgb.size() > 4.) throw std::runtime_error("JPEG color mismatch");
            }
        } else {
            log::info("basalt qwen4", "image decoder %s %dx%d", hardware ? "VAAPI" : "CPU", input.w, input.h);
        }
        vision::Geometry geometry;
        const auto size = vision::fit_size(input.w, input.h, geometry);
        const int nx = size.w / 32, ny = size.h / 32;
        const size_t count = size_t(nx) * ny;
        if (!count || count > max_rows) throw std::out_of_range("image exceeds context");

        vision::Mmproj mp;
        if (!mp.open(core::FileRange(projector), error)) throw std::runtime_error(error);
        const auto& hp = mp.hp();
        if (hp.proj != 2048 || hp.patch != 16 || hp.merge != 2 || hp.layers != 27 ||
            hp.embd != 1152 || hp.heads != 16 || hp.ffn != 4304)
            throw std::invalid_argument("incompatible Qwen4 projector");
        std::vector<float> planar, patches;
        vision::normalize_planar(vision::to_canvas(input, size), planar);
        vision::patchify(planar, size, geometry, patches);
        Encoded image{nx, ny, {}};
        encode(mp, patches, size, image.rows);
        if (image.rows.size() != count * width)
            throw std::runtime_error("image projection failed");
        return image;
    }

    template<class Encode>
    void prepare(const std::string& projector, const std::string& path,
                 std::vector<int32_t>& ids, size_t context, Encode encode, bool verify_decode = false) {
        const auto offset = enclosed_pad(ids, 1);
        if (ids.size() > context) throw std::out_of_range("image exceeds context");
        auto image = project(projector, path, context - ids.size() + 1, encode, verify_decode);
        ids.insert(ids.begin() + offset, image.count() - 1, pad);
        attach(std::move(image), ids, context);
    }

    void load(const std::string& path, const std::vector<int32_t>& ids, size_t context) {
        std::ifstream file(path, std::ios::binary);
        std::array<int32_t, 5> header{};
        auto read = [&](auto& values) {
            return bool(file.read(reinterpret_cast<char*>(values.data()), sizeof(values)));
        };
        if (!read(header)) throw std::invalid_argument("invalid image embeddings file");
        if (header[0] == media_magic) {
            // The request wrapper describes a single embedded image record.
            if (header[1] != 1 || header[2] != 0 || header[3] != 0 ||
                !file.ignore(sizeof(int32_t)) || !read(header))
                throw std::invalid_argument("invalid image embeddings record");
        }
        const auto [magic, count, nx, ny, row_width] = header;
        if (magic != embeddings_magic || count <= 0 || size_t(count) > context ||
            nx <= 0 || ny <= 0 || int64_t(nx) * ny != count || row_width != width)
            throw std::invalid_argument("invalid image embeddings geometry");
        Encoded image{nx, ny, std::vector<float>(size_t(count) * width)};
        if (!file.read(reinterpret_cast<char*>(image.rows.data()), image.rows.size() * sizeof(float)) ||
            file.peek() != std::char_traits<char>::eof())
            throw std::invalid_argument("invalid image embeddings length");
        attach(std::move(image), ids, context);
    }

private:
    static size_t enclosed_pad(const std::vector<int32_t>& ids, size_t count) {
        const auto it = std::find(ids.begin(), ids.end(), pad);
        if (it == ids.begin() || count >= size_t(ids.end() - it) ||
            it[-1] != 248053 || it[count] != 248054 ||
            !std::all_of(it, it + count, [](int32_t id) { return id == pad; }) ||
            std::find(it + count, ids.end(), pad) != ids.end())
            throw std::invalid_argument("expected one enclosed image pad run");
        return size_t(it - ids.begin());
    }

    void attach(Encoded image, const std::vector<int32_t>& ids, size_t context) {
        if (ids.size() > context) throw std::out_of_range("image exceeds context");
        start = enclosed_pad(ids, image.count());
        positions.resize(3 * context);
        std::vector<int64_t> tokens(ids.begin(), ids.end()), runs;
        const auto error = vision::mrope_positions(tokens.data(), tokens.size(), {pad},
            {{int64_t(image.count()), image.nx, image.ny}}, context, positions.data(), runs);
        if (!error.empty()) throw std::invalid_argument(error);
        rows = std::move(image.rows);
    }
};

template<class Encode>
void check_picture(const char* projector, const char* path, const char* reference, Encode encode) {
    Picture picture;
    std::vector<int32_t> ids{248053, Picture::pad, 248054};
    picture.prepare(projector, path, ids, 2048, [&](const auto& mp, const auto& patches, auto size, auto& rows) {
        std::string error;
        vision::CpuEncoder cpu;
        std::vector<float> ref;
        if (reference) ref.resize(patches.size() / (768 * 4) * 2048);
        else if (!cpu.init(mp, 6, true, false, error) || !cpu.encode(patches, size, ref))
            throw std::runtime_error("CPU projection failed " + error);
        const auto start = std::chrono::steady_clock::now();
        encode(mp, patches, size, rows);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (ref.size() != rows.size()) throw std::runtime_error("vision output shape");
        if (reference) {
            std::ifstream input(reference, std::ios::binary);
            if (!input.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float)) ||
                input.peek() != std::char_traits<char>::eof())
                throw std::invalid_argument("invalid FP32 image reference");
        }
        double norm = 0, error2 = 0, peak = 0, relative = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            const double diff = std::abs(double(ref[i]) - rows[i]);
            norm += double(ref[i]) * ref[i];
            error2 += diff * diff;
            peak = std::max(peak, diff);
            relative = std::max(relative, diff / std::max(1e-6, std::abs(double(ref[i]))));
        }
        const double l2 = std::sqrt(error2 / norm);
        std::printf("%dx%d %zu floats GPU %.4fs max_abs %.7g max_rel %.7g relative_L2 %.7g\n",
                    size.w, size.h, rows.size(), seconds, peak, relative, l2);
        if (!(l2 <= 0.15)) throw std::runtime_error("image projection parity failed");
    }, true);
}

}  // namespace basalt::models::qwen4exp::matched
