// src/core/expert_tier_ram_route.inc - route, publish_held, land_ram, and rank helpers extracted from expert_tier_ram.cpp.
#pragma once

// Non-evicting flat byte-packed PCIe fetch scratch from headroom left after base/ext VRAM slots. Before the first
bool ExpertTier::held(int layer, int e) const {
    return res_[(size_t) layer * n_expert_ + e] >= 0 || peer_blob(layer, e) != nullptr;
}

// The lossy routing flags' table, counters and zero row, once the slots are placed; off when every expert is held.
bool ExpertTier::open_route(std::string& err) {
    const bool good = s_.route_tail_skip_share > 0.0f || s_.route_substitution_gap > 0.0f;
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f && !good) return true;
    bool all = true;
    for (int l = 0; all && l < n_layers_; ++l)
        for (int e = 0; all && e < n_expert_; ++e) all = held(l, e);
    if (all) {
        if (s_.route_tail_skip > 0) basalt::log::info(s_.area.c_str(), "route-tail-skip is off: every expert is held by a GPU");
        if (s_.route_prior > 0.0f) basalt::log::info(s_.area.c_str(), "route-prior is off: every expert is held by a GPU");
        if (s_.route_tail_skip_share > 0.0f)
            basalt::log::info(s_.area.c_str(), "route-tail-skip-share is off: every expert is held by a GPU");
        if (s_.route_substitution_gap > 0.0f)
            basalt::log::info(s_.area.c_str(), "route-substitution-gap is off: every expert is held by a GPU");
        return true;
    }
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (cudaMalloc((void**) &held_dev_, n * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, n * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, kRouteCounts * 8) != cudaSuccess || cudaMemset(route_counts_, 0, kRouteCounts * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    route_tail_skip_share_ = s_.route_tail_skip_share;
    route_substitution_gap_ = s_.route_substitution_gap;
    weight_policy_ = route_good_lossy();
    if (weight_policy_) {
        w_score_.assign(n, 0u);
        w_mark_.assign((size_t) n_expert_, 0);
        w_seen_.assign((size_t) n_expert_, 0);
        w_at_.assign((size_t) n_expert_, -1);
    }
    return true;
}

void ExpertTier::publish_held(cudaStream_t stream, uint32_t layer_mask) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    const size_t ne = (size_t) n_expert_;
    const bool has_file = homes_.file > 0;
    for (int l = 0; l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            const bool all_layer = layer < 32 && ((layer_mask >> layer) & 1u) != 0;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                const int32_t v = (all_layer || held(layer, e)) ? 0 : (has_file && !pinned(layer, e)) ? kernels::ResidentTabs::kInFile : -1;
                c |= v != pub[e];
                pin[e] = pub[e] = v;
            }
            return c;
        };
        if (!changed(l)) {
            ++l;
            continue;
        }
        int hi = l + 1;
        while (hi < n_layers_ && changed(hi)) ++hi;
        cudaMemcpyAsync(held_dev_ + (size_t) l * ne, held_pin_ + (size_t) l * ne, (size_t) (hi - l) * ne * 4, cudaMemcpyHostToDevice, stream);
        l = hi + 1;   // layer hi was checked (and is unchanged, or past the end)
    }
    cudaEventRecord(held_ev_, stream);
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    return t;
}

// The RAM tier's experts have landed (the pass's pinned staging is freed by then): its spans are pinned.
bool ExpertTier::land_ram(std::string& err) {
    if (!ram_queued_) return true;
    if (shared_held_) return shared_await_landed(err);
    if (ram_backing_.joinable()) {
        ram_backing_.join();
        for (int l = 0; l < n_layers_; ++l) ram_[(size_t) l] = ram_allocations_[(size_t) l].data();   // where each landed
    }
    if (cover_ > 0) {
        uint64_t host_pinned = 0;
        for (const auto& a : ram_allocations_)
            if (a.allocation_pinned()) host_pinned += a.capacity();
        if (s_.diag_tier_pin_layers >= 0 && s_.diag_tier_pin_layers < n_layers_) {
            ram_pins_.assign((size_t) n_layers_, {});
            for (int l = 0; l < s_.diag_tier_pin_layers; ++l)
                ram_pins_[(size_t) l] = core::pin_ram(ram_allocations_[(size_t) l], {}, /*mapped=*/false);
            for (int l = s_.diag_tier_pin_layers; l < n_layers_; ++l) {
                ram_pins_[(size_t) l].capped = true;
                ram_pins_[(size_t) l].refused = "diag pin layer cap";
                ram_pins_[(size_t) l].lock_note = "none (kept pageable)";
            }
        } else if (ram_pins_.empty()) {
            ram_pins_ = core::pin_ram_spans(ram_allocations_, /*mapped=*/false);
        } else {
            for (size_t i = 0; i < ram_pins_.size(); ++i)
                if (!ram_pins_[i].registered_bytes && ram_pins_[i].refused.empty())
                    ram_pins_[i] = core::pin_ram(ram_allocations_[i], {}, false);
        }
        if (host_pinned)
            basalt::log::info(s_.area.c_str(), "RAM expert tier: %.2f GiB CUDA-pinned through host VMM", host_pinned / 1073741824.0);
        ++backing_epoch_;
        int unpinned = 0;
        for (const core::RamPin& p : ram_pins_) unpinned += p.registered_bytes == 0;
        if (unpinned > 0)
            basalt::log::warn(s_.area.c_str(), "RAM expert tier: %d of %d layers not pinned, locked: %s", unpinned, n_layers_,
                              ram_pins_[(size_t) n_layers_ - 1].lock_note.c_str());
        // Pinned past what the driver backs, the runtime stops answering on every card, and returning the pages does not
        // bring it back: the start ends here rather than at the first request.
        std::vector<int> cards{-1};   // the main card is the current one
        for (const auto& p : peers_) cards.push_back(p->device());
        std::string dead;
        if (!core::devices_allocate(cards, dead)) {
            err = s_.name + ": the device cannot allocate after pinning the RAM tier (" + dead +
                  "); pin less with a smaller --resident-budget-gib";
            return false;
        }
    }
    // Drop the experts' file pages on small ranges or when memory is tight; keep them cached when plenty of RAM remains free.
    if (!should_keep_page_cache(s_.range.size()))
        platform::advise_dontneed(s_.fd, s_.range.offset, s_.range.size());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ram_t0_).count();
    uint64_t loaded_bytes = 0;
    for (int l = 0; l < n_layers_; ++l) loaded_bytes += held_bytes(l);
    basalt::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s",
                 (double) loaded_bytes / 1073741824.0, cover_, n_expert_, s);
    return true;
}

int ExpertTier::ranked(int layer, int r) const {
    return rank_.empty() ? r : rank_[(size_t) layer * n_expert_ + r];
}

void ExpertTier::append_profile(std::vector<std::pair<int32_t, int32_t>>& pairs) const {
    if (profile_looks_.empty()) return;
    std::vector<int32_t> order((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        for (int r = 0; r < n_expert_; ++r) order[(size_t) r] = ranked(l, r);
        rank_by_lookups(order, profile_looks_.data() + (size_t) l * n_expert_, [this, l](int e) { return blob_bytes_at(l, e); });
        for (int e : order) pairs.emplace_back(s_.profile_layer_lo + l, e);
    }
}

// Read the full profile, keeping experts in file order within each layer owned by this tier.
bool ExpertTier::load_rank(std::string& err) {
    const std::string& path = s_.expert_profile;
    if (path.empty()) return true;
    const int total_layers = s_.profile_layers > 0 ? s_.profile_layers : n_layers_;
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot read the expert profile " + path;
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    if (!core::read_expert_profile(core::FileRange{path, 0, bytes}, total_layers, n_expert_, pairs, slots, err)) return false;
    return core::build_expert_rank(pairs, total_layers, s_.profile_layer_lo, n_layers_, n_expert_, rank_, err);
}

