// src/models/hy4flash/dfly.cpp - the target window tap and the per-session DFly hooks.
#include "models/hy4flash/dfly_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/hy4flash/dfly_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <utility>

namespace basalt::models::hy4flash {

std::unique_ptr<DflyTap> DflyTap::create(const DflyDims& d, int sel_cap, std::string& err) {
    std::unique_ptr<DflyTap> t(new DflyTap());
    cudaGetDevice(&t->device_);
    t->E_ = d.E;
    t->cap_ = sel_cap;
    t->layers_ = d.layers;
    t->idx_layers_ = d.idx_layers;
    if (cudaMalloc(&t->hid_, (size_t) kDflyTapRows * d.E * 4) != cudaSuccess ||
        cudaMalloc(&t->sel_, (size_t) d.layers * kDflyTapRows * sel_cap * 4) != cudaSuccess) {
        err = "out of device memory for the drafter's tap";
        return nullptr;
    }
    return t;
}

DflyTap::~DflyTap() {
    const core::OnDevice on(device_);
    if (hid_) cudaFree(hid_);
    if (sel_) cudaFree(sel_);
}

void DflyTap::begin_window(int64_t pos0) {
    pos0_ = pos0;
    hid_ok_ = 0;
    std::fill(std::begin(sel_ok_), std::end(sel_ok_), 0u);
}

void DflyTap::invalidate() { begin_window(-1); }

void DflyTap::hidden(int row, const float* fin, void* stream) {
    if (row < 0 || row >= kDflyTapRows) return;
    cudaMemcpyAsync(hid_ + (size_t) row * E_, fin, (size_t) E_ * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    hid_ok_ |= 1u << row;
}

void DflyTap::selection(int layer, int row, const int32_t* cells, int n, void* stream) {
    if (row < 0 || row >= kDflyTapRows || n > cap_) return;
    for (int i = 0; i < layers_; ++i) {
        if (idx_layers_[(size_t) i] != layer) continue;
        n_[row][i] = n;
        if (n > 0)
            cudaMemcpyAsync(sel_ + ((size_t) i * kDflyTapRows + row) * cap_, cells, (size_t) n * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
        sel_ok_[row] |= 1u << i;
    }
}

int DflyTap::source_row(int64_t pos) const { return dfly_source_row(pos0_, hid_ok_, sel_ok_, layers_, pos); }

DflyHook::DflyHook() = default;
DflyHook::~DflyHook() = default;

void DflyHook::release() {
    tap_.reset();
    runner_.reset();
    row0_ = -1;
    pending_ = 0;
}

void DflyHook::begin_window(int64_t pos0) {
    if (tap_) tap_->begin_window(pos0);
}

void DflyHook::invalidate() {
    if (tap_) tap_->invalidate();
    row0_ = -1;
    pending_ = 0;
}

void DflyHook::hidden(int first, int n, const float* fin, void* stream) {
    if (!tap_ || row0_ < 0) return;
    for (int i = 0; i < n; ++i) tap_->hidden(row0_ + first + i, fin + (size_t) i * w_->dims.E, stream);
}

void DflyHook::selection(int layer, int t, const int32_t* cells, int n, void* stream) {
    if (tap_ && row0_ >= 0) tap_->selection(layer, row0_ + t, cells, n, stream);
}

bool DflyHook::init(const DflyWeights* w, int sel_cap, int64_t ctx, std::function<bool(int32_t, float*)> embed,
                    const std::string& dump, KvRow row, std::string& err) {
    if (!w) return true;
    row_ = row;
    dump_ = dump;
    embed_ = embed;
    w_ = w;
    ctx_ = ctx;
    tap_ = DflyTap::create(w->dims, sel_cap, err);
    if (!tap_) return false;
    DflyRunner::Env env;
    env.w = w;
    cudaGetDevice(&env.device);
    env.embed = std::move(embed);
    env.sel_cap = sel_cap;
    env.row = row;
    runner_ = DflyRunner::create(env, err);
    if (!runner_) {
        tap_.reset();
        w_ = nullptr;
        return false;
    }
    return true;
}

model::Result DflyHook::draft_begin(int32_t anchor, int64_t pos, int n, const std::vector<uint8_t*>& cache, void* stream,
                                    int64_t rope_pos) {
    if (!runner_) return {model::Status::NotImplemented, "hy4flash: the pack has no drafter, or --spec is 0"};
    pending_ = 0;
    n = w_->dims.draft_count(n, pos, ctx_);
    if (!n) return {};
    const int row = tap_->source_row(pos);
    if (row < 0) return {};   // no hidden state to draft from (a prompt's end): the window goes plain
    const void* caches[kDflyMaxLayers];
    for (int i = 0; i < w_->dims.layers; ++i) caches[i] = cache[(size_t) w_->dims.kv_layers[(size_t) i]];
    std::string err;
    if (!runner_->begin(anchor, pos, n, *tap_, row, caches, stream, err, rope_pos)) return {model::Status::Error, "hy4flash: " + err};
    pending_ = n;
    if (!dump_.empty() && dumped_ < 200) {   // --diag-dump: this block's inputs, for a comparison with a reference
        ++dumped_;
        cudaStreamSynchronize((cudaStream_t) stream);
        const std::string base = dump_ + "/dfly_" + std::to_string(pos) + "_";
        auto put = [&](const std::string& name, const void* dev, size_t bytes) {
            std::vector<uint8_t> h(bytes);
            basalt::core::device_copy(h.data(), dev, bytes, cudaMemcpyDeviceToHost);
            if (std::FILE* f = std::fopen((base + name).c_str(), "wb")) {
                std::fwrite(h.data(), 1, bytes, f);
                std::fclose(f);
            }
        };
        dump_pos_ = pos;
        dump_anchor_ = anchor;
        dump_n_ = n;
        put("hid.f32", tap_->hidden_row(row), (size_t) w_->dims.E * 4);
        for (int i = 0; i < w_->dims.layers; ++i)
            if (tap_->count(i, row) < 0 && row_ == KvRow::Fp16) put("kv" + std::to_string(i) + ".f16", caches[i], (size_t) pos * kDflyRowWidth * 2);
    }
    return {};
}

model::Result DflyHook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream,
                                  const model::ModelSession::DraftNeed& need, bool sampled_chance) {
    if (!runner_) return {model::Status::NotImplemented, "hy4flash: the pack has no drafter, or --spec is 0"};
    n = 0;
    if (pending_ == 0) return {};
    std::string err;
    int32_t tok[kDflyMaxDrafts];
    float ch[kDflyMaxDrafts];
    const int block = pending_, most = std::min(max_n, block);
    pending_ = 0;
    int made = 0;
    std::function<bool(const float*, int)> wanted;
    if (need) wanted = [&](const float* c, int j) { return j < most && need(c, j, most); };
    if (!runner_->finish(tok, ch, made, stream, err, on_row_, wanted, sampled_chance)) return {model::Status::Error, "hy4flash: " + err};
    if (dump_pos_ >= 0 && !dump_.empty()) {   // --diag-dump: what the block computed
        std::vector<float> z((size_t) w_->dims.query_rows(block) * w_->dims.E), a(w_->dims.E), m(w_->dims.E);
        runner_->copy_block(z.data(), w_->dims.query_rows(block), stream);
        embed_(dump_anchor_, a.data());
        embed_(w_->dims.mask_id, m.data());
        const std::string base = dump_ + "/dfly_" + std::to_string(dump_pos_) + "_out_";
        auto wr = [&](const char* name, const void* p, size_t bytes) {
            if (std::FILE* f = std::fopen((base + name).c_str(), "wb")) { std::fwrite(p, 1, bytes, f); std::fclose(f); }
        };
        wr("z.f32", z.data(), z.size() * 4);
        wr("anchor_emb.f32", a.data(), a.size() * 4);
        wr("mask_emb.f32", m.data(), m.size() * 4);
        wr("tok.i32", tok, (size_t) made * 4);
        dump_pos_ = -1;
    }
    n = std::min(max_n, made);
    std::copy(tok, tok + n, ids);
    std::copy(ch, ch + n, conf);
    return {};
}

}  // namespace basalt::models::hy4flash
