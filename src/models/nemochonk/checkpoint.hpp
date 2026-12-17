#pragma once

#include "nano.hpp"
#include "attention.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::models::nemochonk {

// The session owns the allocations. A checkpoint snapshots the forward-only GDP state.
// The eight positional caches stay resident until a conversation is parked.
class CheckpointSession : public model::ModelSession {
protected:
    explicit CheckpointSession(int context, bool fp8 = false) : context_(context), fp8_(fp8) {}
    const int context_;
    const bool fp8_;
    cudaStream_t st_ = nullptr;
    Recurrent* states_ = nullptr;
    uint16_t* kv_ = nullptr;
    float* mtp_hidden_ = nullptr;
    int cache_layers() const { return kv_layers + (mtp_hidden_ ? 1 : 0); }
    // The drafter uses its own BF16 cache independently of the target KV type.
    int cache_words(int layer) const { return fp8_ && layer < kv_layers ? fp8_row_bytes/2 : 640; }
    int next_ = 0;
    bool has_logits_ = false;

public:
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& state) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& cells, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& cells, int64_t positions) override;

private:
    // restore_cells lands before running_restored. No decode may use a half-restored pair.
    int restored_rows_ = -1;
};

}  // namespace basalt::models::nemochonk
