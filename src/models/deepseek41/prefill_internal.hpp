// Per-card workspace and queued progress records for the DeepSeek prompt loop.
#pragma once

#include "models/deepseek41/prefill_ffn.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace basalt::models::deepseek41::prefill_detail {

// One card's part of the run: its ops' layer state stands there already, this is the chunk's working set.
struct Card {
    std::unique_ptr<PrefillFfn> ffn;
    std::vector<void*> allocs;
    bool batch_open = false;   // this card's ops hold this read's batched attention
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn = nullptr, *moe = nullptr,
          *sh = nullptr, *sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
          *rlogits = nullptr, *rw = nullptr, *kv_dev = nullptr, *rows_all = nullptr;
    int32_t *ids = nullptr, *ids_next = nullptr;   // the layer's routing; with --low-ram a forecast of the next one's
    uint8_t* q8 = nullptr;
    cudaStream_t stage_st = nullptr;          // the Engram H2D copies of the layer ahead, beside this card's stream
    cudaEvent_t stage_host[2] = {nullptr, nullptr};   // a host piece's copy is done, so its slot may be refilled
    uint8_t* stage_raw = nullptr;             // a chunk's raw Engram rows, expanded on the card
    size_t stage_raw_bytes = 0;
    cudaEvent_t stage_ready = nullptr;        // the staged layer's last copy is done
    cudaEvent_t stage_free = nullptr;         // the last user of rows_all is done with it
    std::vector<cudaEvent_t> wait_ev;         // [2 per Engram layer] the layer's stream around its wait
};

struct Tick {
    const std::function<void(int)>* fn = nullptr;
    int tokens = 0;
};
inline void CUDART_CB tick(void* p) {
    const Tick* t = (const Tick*) p;
    if (t->fn && *t->fn) (*t->fn)(t->tokens);
}

}  // namespace basalt::models::deepseek41::prefill_detail

namespace basalt::kernels {
struct RouterArgs;
}

namespace basalt::models::deepseek41 {

class DsModel;

// --low-ram: the next layer's router over this layer's normed input names most of its experts; sets `ahead` to the
// rows forecast for `prepare_routed`.
void forecast_next_router(DsModel& m, prefill_detail::Card& cd, int il, int yl, int cut, int T, int n_run, int cap,
                          const basalt::kernels::RouterArgs& ra, cudaStream_t st, int& ahead);

}  // namespace basalt::models::deepseek41
