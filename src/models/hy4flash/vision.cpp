// src/models/hy4flash/vision.cpp - see vision.hpp.
#include "models/hy4flash/vision.hpp"

#include <algorithm>

namespace basalt::models::hy4flash {

bool plan_image(int w, int h, ImagePlan& p, std::string& err) {
    if (w <= 0 || h <= 0) { err = "an empty image"; return false; }
    if (std::max(w, h) / (double) std::min(w, h) > kMaxAspect) {
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + "; the aspect ratio must stay under " +
              std::to_string(kMaxAspect);
        return false;
    }
    const vision::Geometry g = vision_geometry();
    p.canvas = vision::fit_size(w, h, g);
    const int f = g.patch * g.merge;
    p.gx = p.canvas.w / g.patch;
    p.gy = p.canvas.h / g.patch;
    p.ow = p.canvas.w / f;
    p.oh = p.canvas.h / f;
    return true;
}

void image_patches(const vision::Image& src, const ImagePlan& plan, std::vector<float>& patches) {
    std::vector<float> planar;
    vision::normalize_planar(vision::to_canvas(src, plan.canvas), planar);
    vision::patchify(planar, plan.canvas, vision_geometry(), patches);
}

}  // namespace basalt::models::hy4flash
