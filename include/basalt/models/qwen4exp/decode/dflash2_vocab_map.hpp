// include/basalt/models/qwen4exp/decode/dflash2_vocab_map.hpp - device id map, optional 2-bit screening copy, and
// context-row upload staging for a block drafter's int8 top-k head (shared by DFlash 2 and DMTP).
#pragma once

#include "basalt/kernels/head_topk.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// Owns the device row-id map (`base` listed tokens, `Dflash2CtxRows::kRows` context rows, `-1` padding to a multiple of
/// 128), an optional 2-bit screening copy of those rows, and pinned staging for async context-row uploads ahead of
/// `head_topk::run` / `head_topk::run_screened`.
class Dflash2VocabMap {
public:
    Dflash2VocabMap() = default;
    ~Dflash2VocabMap() { reset(); }
    Dflash2VocabMap(const Dflash2VocabMap&) = delete;
    Dflash2VocabMap& operator=(const Dflash2VocabMap&) = delete;

    /// The device bytes an int8 top-k head allocates for `vocab` and up to `max_columns` scored columns (top-k scratch,
    /// plus the row-id map and 2-bit screening copy when `vocab` is listed).
    static uint64_t plan_bytes(const FileRange& vocab, int64_t n_vocab, int top_k, int max_columns);

    /// Initializes the map from `vocab` when non-empty (leaving the map off when empty); refuses a malformed list.
    /// When `i8_planes` and `i8_scales` are given, opportunistically builds a 2-bit screening copy of the listed rows.
    bool init(const FileRange& vocab, int64_t n_vocab, int top_k, const char* tag, std::string& err,
              const uint8_t* i8_planes = nullptr, const float* i8_scales = nullptr);

    /// Releases device and host resources; drains any in-flight staging copy first.
    void reset();

    /// Notes a prompt's latest unlisted tokens into the context ring (safe beside concurrent `send` calls).
    void note_prompt(const int32_t* ids, int64_t n);

    /// Notes `anchors` (n >= 0) and uploads any newly noted context rows into `map_` (and `screen_`) on `s`, ahead of the draft.
    bool send(const int32_t* anchors, int n, cudaStream_t s, const char* tag, std::string& err,
              Dflash2CtxRows::Upload* updated = nullptr);

    bool on() const { return map_ != nullptr; }
    const int32_t* map() const { return map_; }
    const void* screen() const { return screen_; }
    int64_t rows() const { return n_rows_; }

private:
    int32_t* map_ = nullptr;
    void* screen_ = nullptr;
    const uint8_t* i8_planes_ = nullptr;
    const float* i8_scales_ = nullptr;
    int64_t n_base_ = 0, n_rows_ = 0;
    Dflash2CtxRows ctx_;
    std::mutex ctx_mu_;
    int32_t* h_stage_ = nullptr;
    cudaEvent_t stage_done_ = nullptr;
    bool stage_pending_ = false;
};

}  // namespace basalt::core
