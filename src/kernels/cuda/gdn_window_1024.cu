// src/kernels/cuda/gdn_window_1024.cu - see gdn_window_1024.hpp.
#include "gdn_window.cuh"
#include "gdn_window_1024.hpp"

namespace basalt::kernels::gdn1024 {
namespace {
constexpr int NJ = 1024 / 256;
}

RecFn rec(int max_t) {
    return max_t <= 2 ? rec_kernel<2, NJ> : max_t <= 4 ? rec_kernel<4, NJ> : max_t <= 8 ? rec_kernel<8, NJ> : rec_kernel<16, NJ>;
}
RecFn rec_split(int max_t) {
    return max_t <= 2   ? rec_split_kernel<2, NJ>
           : max_t <= 4 ? rec_split_kernel<4, NJ>
           : max_t <= 8 ? rec_split_kernel<8, NJ>
                        : rec_split_kernel<16, NJ>;
}
SegFn rec_seg(int max_t) {
    return max_t <= 2   ? rec_seg_kernel<2, NJ>
           : max_t <= 4 ? rec_seg_kernel<4, NJ>
           : max_t <= 8 ? rec_seg_kernel<8, NJ>
                        : rec_seg_kernel<16, NJ>;
}
RecFn rec_tree32() { return rec_tree32_kernel<NJ>; }
GatesFn gates(bool added) { return added ? gates_kernel<NJ, true> : gates_kernel<NJ, false>; }

}  // namespace basalt::kernels::gdn1024
