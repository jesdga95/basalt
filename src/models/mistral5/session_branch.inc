model::Result Session::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                      core::ConversationSegmentPool* pool) {
    return save_branch_cells(kv, positions, pool, 0, false);
}

std::shared_ptr<core::ConversationPrefix> Session::park_prefix(int64_t positions, int64_t kept, size_t& unused) const {
    unused = 0;
    if (!document_checkpoints() || positions <= 0 || positions > backed_) return {};
    auto p = branch_.lock();
    if (!p || !p->host_copy || !p->valid || p->shared) return {};
    // Saving the running state settles the previous window first. Protect
    // its predecessor too, since a new token supplies the preceding MTP key.
    const int64_t start = win_rows_ ? std::min(positions, win_pos_) : positions;
    const size_t n = p->storage.size();
    if (start < 1 || !n || n < park::lendable(positions, kept, cs_, SIZE_MAX) ||
        n >= cells_bytes(positions)) return {};
    const size_t safe = cells_bytes(std::min(shared_end_, start - 1));
    if (safe < n) {
        // After a late edit, keep the intact rows on a full switch. Avoid
        // pinning more unused data than we would save. A continuation
        // can still earn a new prefix at its own boundary.
        if (kept || safe < n - safe) return {};
        unused = n - safe;
    }
    return p;
}

size_t Session::replaceable_segments(int64_t positions) const {
    return document_checkpoints() ? cells_bytes(positions) / core::ConversationBuffer::segment_bytes : 0;
}

model::Result Session::save_branch_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                        core::ConversationSegmentPool* pool, int64_t kept, bool exchanging) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    if (!kv_layers_.empty()) {
        auto save_one = [&](uint8_t* ptr, int64_t stride, const char* what) -> model::Result {
            core::ConversationKv k;
            k.format = kCellFormat;
            k.page_size = 1;
            k.cells = positions;
            k.head_dim = stride;
            k.k.resize_for_overwrite((size_t) positions * (size_t) stride, pool);
            if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                    return park::download(p, ptr + at, n);
                }))
                return {model::Status::Error, std::string("mistral5: reading the ") + what + " failed"};
            kv.push_back(std::move(k));
            return {};
        };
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
    const bool solo = document_checkpoints();
    const size_t before = pool ? pool->bytes() : 0;
    // If a complete shared prefix still belongs to this session, both
    // sides of an exchange contain the very same bytes. The incoming image
    // owns the backing until the outgoing image takes its own reference.
    if (pool && exchanging && !kept && solo) {
        auto p = branch_.lock();
        if (p && p->valid && p->shared && p->shared == p->storage.size() &&
            p->shared < cells_bytes(positions) && p->shared <= cells_bytes(backed_))
            k.prefix = std::move(p);
    }
    const size_t fresh = pool && kept && solo && branch_.expired()
        ? park::lendable(positions, kept, cs_, before) : 0;
    // For RAM-only snapshots, every segment is materialized. A matching
    // pointer plus the first-dirty boundary proves that the entire prefix
    // still contains the session's bytes. Grow it on a longer continuation.
    auto* workers = solo && m_.tier() ? m_.tier()->pool() : nullptr;
    if (!pool && (kept || exchanging) && solo && !k.prefix) {
        auto p = branch_.lock();
        const size_t want = park::lendable(positions, kept, cs_, SIZE_MAX);
        size_t unused = 0;
        if (auto retained = park_prefix(positions, kept, unused)) {
            k.prefix = std::move(retained);
            if (unused) k.prefix_limit = k.prefix->storage.size() - unused;
        } else if (p && !p->host_copy && p->valid && !p->shared && p->storage.size() >= want &&
                   p->storage.size() <= cells_bytes(shared_end_) && p->storage.size() < cells_bytes(positions)) {
            k.prefix = std::move(p);
        } else if (want && (!p || !p->shared)) {
            k.prefix = std::make_shared<core::ConversationPrefix>();
            k.prefix->storage.resize_for_overwrite(want);
            if (!park::read(k.prefix->storage, cells_, stream_, workers, running_bytes()))
                return {model::Status::Error, "mistral5: reading the branch prefix failed"};
            k.prefix->host_copy = true;
        }
    }
    const size_t shared = k.prefix ? park::extent(k) : fresh;
    if (fresh) {
        k.prefix = std::make_shared<core::ConversationPrefix>();
        k.prefix->storage.resize_for_overwrite(shared, pool);
        if (before - pool->bytes() != shared)
            return {model::Status::Error, "mistral5: the branch reserve does not hold full segments"};
        k.prefix->shared = shared;
    }
    if (shared) k.format = k.prefix->shared ? kBranchFormat : kHostBranch;
    k.k.resize_for_overwrite(cells_bytes(positions) - shared, pool);
    const size_t warm = pool ? before - pool->bytes() - fresh : 0;
    if (!park::read(k.k, cells_ + shared, stream_, workers, running_bytes(), warm))
        return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    if (shared) {
        branch_ = kv.front().prefix;
        shared_end_ = (int64_t) ((shared + cs_ - 1) / cs_);
    }
    return {};
}
