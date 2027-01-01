// Conversation image capture, restore and transfer. Included inside the mistral5 namespace.
int64_t Session::reusable_prefix(int64_t positions, const core::ConversationKvReuse& reuse) const {
    if (stale_ || positions <= 0 || positions > m_.context() || restored_tokens_ <= 0 ||
        reuse.unchanged_tokens <= 0 || reuse.unchanged_tokens > reuse.captured_tokens ||
        reuse.captured_tokens > m_.context() || !reuse.stages.empty() || reuse.kv.empty() ||
        restored_image_ != reinterpret_cast<uintptr_t>(reuse.kv.data()))
        return 0;
    const size_t n_kv = kv_layers_.size();
    const size_t want_n = n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1;
    if (reuse.kv.size() != want_n) return 0;
    // Keep a 16-token overlap before the old tail (covers the MTP row rewritten at pos - 1).
    const int64_t copy_from = std::min({positions, restored_tokens_, reuse.captured_tokens, reuse.unchanged_tokens}) - 16;
    if (copy_from <= 0) return 0;
    auto ok_one = [&](size_t idx, int64_t stride) {
        const core::ConversationKv& k = reuse.kv[idx];
        return stride > 0 && k.format == kCellFormat && k.page_size == 1 && k.cells == reuse.captured_tokens &&
               k.heads == 0 && k.head_dim == stride &&
               k.k.size() == (size_t) reuse.captured_tokens * (size_t) stride &&
               k.v.empty() && k.k_scale.empty() && k.v_scale.empty() && k.pooled.empty();
    };
    if (n_kv > 0) {
        for (size_t i = 0; i < n_kv; ++i)
            if (!ok_one(i, kv_layer_cs_[i])) return 0;
        if (idx_cells_ && !ok_one(n_kv, idx_cs_)) return 0;
    } else if (!ok_one(0, cs_)) {
        return 0;
    }
    return copy_from;
}

size_t Session::cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const {
    if (positions < 0) return 0;
    const size_t n_kv = kv_layers_.size();
    const size_t want_n = n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1;
    auto stride_of = [&](size_t i) -> int64_t {
        if (n_kv > 0) return i < n_kv ? kv_layer_cs_[i] : idx_cs_;
        return cs_;
    };
    if (!reuse) {
        const core::ConversationBuffer empty;
        size_t fresh = want_n * sizeof(core::ConversationKv);
        for (size_t i = 0; i < want_n; ++i) {
            const size_t b = empty.allocation_peak((size_t) positions * (size_t) stride_of(i), false);
            if (b == SIZE_MAX || b > SIZE_MAX - fresh) return SIZE_MAX;
            fresh += b;
        }
        return fresh;
    }
    if (m_.split() || !reusable_prefix(positions, *reuse)) return SIZE_MAX;
    size_t peak = reuse->bytes();
    for (size_t i = 0; i < reuse->kv.size(); ++i) {
        const size_t new_bytes = (size_t) positions * (size_t) stride_of(i);
        const core::ConversationBuffer& b = reuse->kv[i].k;
        const size_t now = b.bytes(), next = b.allocation_peak(new_bytes, true);
        if (next == SIZE_MAX || next < now || next - now > SIZE_MAX - peak) return SIZE_MAX;
        peak += next - now;
    }
    return peak;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

std::vector<size_t> Session::park_prefault_sizes(int64_t positions) const {
    // The prompt may not have backed these positions yet. Match save_park_cells()'s buffer layout.
    std::vector<size_t> sizes;
    if (positions > 0 && positions <= m_.context()) {
        if (!kv_layers_.empty()) {
            for (int64_t stride : kv_layer_cs_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) stride);
            if (idx_cells_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) idx_cs_);
        } else {
            core::ConversationBuffer::append_prefault_sizes(sizes, cells_bytes(positions));
        }
    }
    return sizes;
}

namespace {
// fn(i) for every layer on up to `workers` threads, the caller's among them; fn must not throw.
template <class Fn> bool each_layer(size_t n, size_t workers, const Fn& fn) {
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    const auto loop = [&] {
        for (size_t i; (i = next.fetch_add(1)) < n;)
            if (!fn(i)) ok = false;
    };
    std::vector<std::thread> pool;
    try {
        for (size_t t = 1; t < std::min(n, workers); ++t) pool.emplace_back(loop);
    } catch (const std::exception&) {   // fewer threads: the caller's takes the rest
    }
    loop();
    for (std::thread& t : pool) t.join();
    return ok;
}

// Host-VMM rows copy on a few threads from 8192 positions; shorter rows and device copies stay on cudaMemcpy on the caller's thread.
size_t copy_workers(bool host, int64_t positions) {
    return host && positions >= 8192 ? std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 8) : 1;
}
}  // namespace

model::Result Session::save_cells_from(std::vector<core::ConversationKv>& kv, int64_t positions, int64_t copy_from,
                                       core::ConversationSegmentPool* pool, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    const bool reusing = copy_from > 0;
    const size_t n_kv = kv_layers_.size();
    if (!reusing) {
        kv.clear();
        kv.reserve(n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1);
    }
    size_t kept_total = 0;
    const auto prepare = [&](size_t idx, int64_t stride) {   // on this thread: the segment pool is not thread-safe
        core::ConversationKv& k = reusing ? kv[idx] : kv.emplace_back();
        if (!reusing) {
            k.format = kCellFormat;
            k.page_size = 1;
            k.head_dim = stride;
        }
        k.cells = positions;
        k.k.resize_for_overwrite((size_t) positions * (size_t) stride, reusing ? nullptr : pool, reusing);
        if (reusing) kept_total += (size_t) copy_from * (size_t) stride;
    };
    const auto copy_layer = [&](size_t idx, const uint8_t* ptr, int64_t stride, bool host) {
        const size_t offset = (size_t) copy_from * (size_t) stride;
        return kv[idx].k.visit(offset, kv[idx].k.size() - offset, [&](uint8_t* p, size_t n, size_t at) {
            if (host) return std::memcpy(p, ptr + at, n) != nullptr;
            core::map_copy_target(p, n);
            return core::device_copy(p, ptr + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    for (size_t i = 0; i < n_kv; ++i) prepare(i, kv_layer_cs_[i]);
    // KV layers are registered in pk_ first, in order (see session.cpp).
    const size_t workers = copy_workers(card_state(0).pk_.host_vmm(n_kv), positions - copy_from);
    if (!each_layer(n_kv, workers, [&](size_t i) { return copy_layer(i, kv_layers_[i], kv_layer_cs_[i], workers > 1); }))
        return {model::Status::Error, reusing ? "mistral5: reading the cells delta failed" : "mistral5: reading the cells failed"};
    if (n_kv > 0 && !idx_cells_) {
        if (reused_bytes) *reused_bytes = kept_total;
        return {};
    }
    const int64_t tail_cs = n_kv > 0 ? idx_cs_ : cs_;
    prepare(n_kv, tail_cs);
    if (!copy_layer(n_kv, n_kv > 0 ? idx_cells_ : card_state(0).cells_, tail_cs, false))
        return {model::Status::Error,
                std::string("mistral5: reading the ") + (n_kv > 0 ? "indexer cells" : "cells") + (reusing ? " delta failed" : " failed")};
    if (reused_bytes) *reused_bytes = kept_total;
    return {};
}

model::Result Session::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                       core::ConversationSegmentPool* pool) {
    if (!m_.split()) return save_cells_from(kv, positions, 0, pool, nullptr);
    switch (check_park_cells(stale_, positions, backed_, cells_valid_)) {
        case ParkCellsCheck::Ok: break;
        case ParkCellsCheck::Stale: return stale();
        case ParkCellsCheck::NeverRun: return {model::Status::Error, "mistral5: positions that were never run"};
        case ParkCellsCheck::PastValidCells: return {model::Status::Error, "mistral5: positions past valid cells"};
    }
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        if (cudaStreamSynchronize(stream_of(c)) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    }
    kv.clear();
    auto save_one = [&](uint8_t* ptr, int64_t stride, const char* what) -> model::Result {
        core::ConversationKv k;
        k.format = kCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.head_dim = stride;
        k.k.resize_for_overwrite((size_t) positions * (size_t) stride, pool);
        if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::device_copy(p, ptr + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            }))
            return {model::Status::Error, std::string("mistral5: reading the ") + what + " failed"};
        kv.push_back(std::move(k));
        return {};
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (model::Result r = save_one(kv_layers_[i], kv_layer_cs_[i], "cells"); !r.ok()) return r;
        if (idx_cells_)
            if (model::Result r = save_one(idx_cells_, idx_cs_, "indexer cells"); !r.ok()) return r;
        return {};
    }
    core::ConversationKv k;
    k.format = kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    k.k.resize_for_overwrite(cells_bytes(positions), pool);
    const std::vector<CardCells> layouts = cell_layouts(m_);
    bool ok = true;
    for (int c = 0; c < m_.cards() && ok; ++c) {
        const CardSession& cs = card_state(c);
        const core::OnDevice on(m_.card_device(c));
        for (const CardCellSpan& sp : card_cell_spans(layouts, c)) {
            if (sp.bytes == 0) continue;
            if (!cs.cells_ || !copy_cells_span<true>(k.k, cs.cells_, positions, cs.cs_card_, cs_, sp, stream_of(c))) {
                ok = false;
                break;
            }
        }
        // Drain this started card even when a span failed above: the copies
        // already enqueued must land (or be reported) before the stream is left.
        drain_started_card(true, stream_of(c), ok);
    }
    if (!ok) return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    return {};
}

model::Result Session::save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                          core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    if (stale_) return {model::Status::Error, "mistral5: the conversation has no state to save"};
    if (positions < 0 || positions > backed_ || positions > cells_valid_)
        return {model::Status::Error, "mistral5: positions that were never run"};
    if (m_.split()) return save_park_cells(kv, positions, nullptr);
    const int64_t copy_from = reusable_prefix(positions, reuse);
    keep_restored(0);
    if (!copy_from) {
        if (&kv != &reuse.kv) reuse = {};
        else {
            reuse.captured_tokens = 0;
            reuse.unchanged_tokens = 0;
            reuse.stages.clear();
        }
        return save_cells_from(kv, positions, 0, nullptr, nullptr);
    }
    reuse.unchanged_tokens = copy_from;
    if (&kv != &reuse.kv) kv = std::move(reuse.kv);
    return save_cells_from(kv, positions, copy_from, nullptr, reused_bytes);
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t want_n = !kv_layers_.empty() ? kv_layers_.size() + (idx_cells_ ? 1 : 0) : 1;
    if (kv.size() != want_n) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    auto check_one = [&](size_t idx, int64_t stride) {
        return kv[idx].format == kCellFormat && kv[idx].cells == positions && kv[idx].head_dim == stride &&
               kv[idx].k.size() >= (size_t) positions * (size_t) stride;
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (!check_one(i, kv_layer_cs_[i])) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        if (idx_cells_ && !check_one(kv_layers_.size(), idx_cs_))
            return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
    } else if (!check_one(0, cs_)) {
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (m_.tp2()) {
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!ok1) return {model::Status::Error, "mistral5: the second card's stream failed"};
    }
    cells_valid_ = 0;
    keep_restored(0);
    if (m_.split()) {
        for (int c = 0; c < m_.cards(); ++c) {
            const core::OnDevice on(m_.card_device(c));
            if (cudaStreamSynchronize(stream_of(c)) != cudaSuccess)
                return {model::Status::Error, "mistral5: the session stream failed"};
        }
        const std::vector<CardCells> layouts = cell_layouts(m_);
        bool ok = true;
        for (int c = 0; c < m_.cards() && ok; ++c) {
            const CardSession& cs = card_state(c);
            const core::OnDevice on(m_.card_device(c));
            for (const CardCellSpan& sp : card_cell_spans(layouts, c)) {
                if (sp.bytes == 0) continue;
                if (!cs.cells_ || !copy_cells_span<false>(kv[0].k, cs.cells_, positions, cs.cs_card_, cs_, sp, stream_of(c))) {
                    ok = false;
                    break;
                }
            }
            // Drain this started card even when a span failed above: the copies
            // already enqueued must land (or be reported) before the stream is left.
            drain_started_card(false, stream_of(c), ok);
        }
        if (!ok) return {model::Status::Error, "mistral5: writing the cells back failed"};
        cells_valid_ = positions;
        return {};
    }
    const size_t workers = copy_workers(card_state(0).pk_.host_vmm(kv_layers_.size()), positions);
    auto load = [&](size_t idx, uint8_t* ptr, int64_t stride, bool host_rows) {
        return kv[idx].k.visit(0, (size_t) positions * (size_t) stride, [&](const uint8_t* p, size_t n, size_t at) {
            if (host_rows) return std::memcpy(ptr + at, p, n) != nullptr;
            if (core::device_copy(ptr + at, p, n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
            if (!m_.tp2() || ptr != card_state(0).cells_) return true;
            bool ok1 = false;
            m_.tp_worker().run([&] { ok1 = core::device_copy(r1_.cells + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess; });
            return ok1;
        });
    };
    if (!kv_layers_.empty()) {
        if (!each_layer(kv_layers_.size(), workers,
                        [&](size_t i) { return load(i, kv_layers_[i], kv_layer_cs_[i], workers > 1); }))
            return {model::Status::Error, "mistral5: writing the cells back failed"};
        if (idx_cells_ && !load(kv_layers_.size(), idx_cells_, idx_cs_, false))
            return {model::Status::Error, "mistral5: writing the indexer cells back failed"};
        cells_valid_ = positions;
        restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
        restored_tokens_ = positions;
        return {};
    }
    if (!load(0, card_state(0).cells_, cs_, false)) return {model::Status::Error, "mistral5: writing the cells back failed"};
    cells_valid_ = positions;
    restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
    restored_tokens_ = positions;
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (m_.tp2() || !kv_layers_.empty()) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || !src->kv_layers_.empty() ||
        positions < 0 || positions > m_.context() ||
        src->stale_ || positions > src->cells_valid_ || positions > src->backed_ ||
        cs_ == 0 || cs_ != src->cs_)
        return false;
    const std::vector<CardCells> layouts = cell_layouts(m_);
    for (int c = 0; c < m_.cards(); ++c) {
        if (m_.split() && card_cell_spans(layouts, c).empty()) continue;
        const CardSession& dst = card_state(c);
        const CardSession& s = src->card_state(c);
        if (!dst.cells_ || !s.cells_ || !dst.pk_.usable() || !s.pk_.usable()) return false;
    }
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::NotImplemented, "mistral5: incompatible positional caches"};
    const auto& src = static_cast<const Session&>(from);
    const std::vector<CardCells> layouts = cell_layouts(m_);
    std::string err;
    core::CellCopyPlan plan;
    const auto add_streams = [&](const Session& s, int card) {
        const int device = m_.card_device(card);
        plan.add_stream(device, s.stream_of(card));
        if (card == 0) plan.add_stream(device, s.side_);
        const SplitShared* const split = s.m_.split() ? s.m_.split_shared() : nullptr;
        if (split && card >= 0 && card < (int) split->cards.size())
            plan.add_stream(device, split->card(card).side);
    };
    for (int c = 0; c < m_.cards(); ++c) {
        const CardSession& dst = card_state(c);
        const CardSession& s = src.card_state(c);
        const int device = m_.card_device(c);
        add_streams(*this, c);
        add_streams(src, c);
        if (positions == 0) continue;
        if (!m_.split()) {
            plan.contiguous(dst.cells_, s.cells_, (size_t) positions * cs_, device, stream_of(c), src.stream_of(c));
            continue;
        }
        for (const CardCellSpan& sp : card_cell_spans(layouts, c)) {
            if (sp.bytes == 0) continue;
            plan.rows(dst.cells_ + sp.card_offset, s.cells_ + sp.card_offset, (size_t) sp.bytes, positions,
                      dst.cs_card_, s.cs_card_, device, stream_of(c), src.stream_of(c));
        }
    }
    keep_restored(0);
    if (!plan.valid(err) || !plan.drain(err)) {
        cells_valid_ = 0;
        return {model::Status::Error, "mistral5: " + err};
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    cells_valid_ = 0;
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "mistral5: " + err};
    }
    cells_valid_ = positions;
    ds_.pending = 0;
    return {};
}
