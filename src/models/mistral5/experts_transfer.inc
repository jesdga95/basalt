void TierExperts::ring(int l, int rows, const float* x, cudaStream_t stream) {
    Impl& p = *impl_;
    if (l < p.learn_layers && p.residency.all_on_card && p.tier->peers().empty()) return;
    moe_ring(choices(l, rows), rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, false,
             p.direct_on && l < p.pd->layers() ? p.pd->link(l).has : nullptr);
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
             p.seq, stream, /*peer_only=*/true);
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

size_t TierExperts::l2_warm_bytes() const { return impl_->l2_warm; }

void TierExperts::merge(int l, int rows, float* out, cudaStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    if (l >= p.learn_layers || !p.residency.all_on_card || !p.tier->peers().empty())
        moe_merge(choices(l, rows), rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes,
                  p.direct_on && l < p.pd->layers() ? p.pd->link(l) : PeerLink{});
    p.record_merge_event(l, stream);
}

void TierExperts::merge_combine(int l, int rows, const float* weights, const float* card_rows, const float* norm,
                                float eps, float* out, cudaStream_t stream, const WarmRanges& warm) {
    Impl& p = *impl_;
    moe_merge_combine(choices(l, rows), weights, rows, tab(l), p.out_dev, card_rows, norm, eps, out, p.bell_dev, p.seq,
                      stream, warm, p.sm_count);
    p.record_merge_event(l, stream);
}

void TierExperts::abort_window(const std::string& err, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.off) p.fail(err.empty() ? "incomplete expert window" : err);
    finish_peer_window(p, stream);
}
