// src/models/qwen4exp/load/dense_stq.cpp - see dense_stq.hpp.
#include "dense_stq.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/stq_dense.hpp"

#include <cuda_runtime.h>
#include <string>

namespace basalt::models::qwen4exp {

bool DenseStq::place(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt, uint8_t* block, int64_t lb,
                     int64_t le, bool outside, int dev, const void* decode_scratch, basalt::core::LoadPlan& reads,
                     std::string& err) const {
    const basalt::core::FileRange r = mf.range(section_);
    if (r.empty()) {
        err = "dense_stq: the pack has no " + section_ + " section";
        return false;
    }
    // the kernel attributes are configured on the device the block lands on, ahead of any capture
    const basalt::core::OnDevice on(dev);
    basalt::kernels::stq_dense_prepare_device();
    const int file = reads.file(r.path);
    for (const Placed& p : place_plan(lb, le, outside)) {
        const Tensor& t = *p.t;
        const basalt::core::WeightRef* ref = wt.find(t.name);
        if (ref == nullptr) {
            err = "dense_stq: " + t.name + " is in the dense index but not in the weight table";
            return false;
        }
        if (ref->ne0 != (int64_t) t.in || ref->ne1 != (int64_t) t.out) {
            err = "dense_stq: " + t.name + " is " + std::to_string(t.out) + " x " + std::to_string(t.in) +
                  " in the index, " + std::to_string(ref->ne1) + " x " + std::to_string(ref->ne0) + " in the model";
            return false;
        }
        if (t.offset > r.bytes || t.blob_bytes() > r.bytes - t.offset) {
            err = "dense_stq: " + t.name + "'s " + std::to_string(t.blob_bytes()) + " B at offset " +
                  std::to_string(t.offset) + " run past the " + section_ + " section's " + std::to_string(r.bytes) +
                  " B";
            return false;
        }
        // one read: the whole blob (trellis, then suh, then svh) lands back to back at the block's offset
        basalt::core::LoadItem c;
        c.file = file;
        c.off = r.offset + t.offset;
        c.bytes = t.blob_bytes();
        c.dev = block + p.at;
        c.device = dev;
        reads.add(c);
        uint8_t* trellis = block + p.at;
        const uint16_t* suh = reinterpret_cast<const uint16_t*>(trellis + t.trellis_bytes());
        const uint16_t* svh = reinterpret_cast<const uint16_t*>(trellis + t.trellis_bytes() + t.suh_bytes());
        if (!wt.set_stq(t.name, trellis, suh, svh, t.rate_n, t.window, decode_scratch)) {
            err = "dense_stq: " + t.name + " already has another form (native, int8 or STQ) or an invalid rate/window";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::qwen4exp