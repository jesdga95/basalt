// src/models/deepseek41/ops_kernels.cpp - KernelOps setup, cache save and restore, batch opening and position staging.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/adapter/apply.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/vmm.hpp"

namespace basalt::models::deepseek41 {

KernelOps::~KernelOps() {
    close_batch();
    core::OnDevice here(dev_);
    for (cudaEvent_t e : br_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaStream_t s : br_)
        if (s) cudaStreamDestroy(s);
    for (void* p : allocs_) cudaFree(p);
}

bool KernelOps::init(uint64_t extra_fixed, std::string& err) {
    core::OnDevice here(dev_);
    const int nl = g_.n_layers;
    int least = 0, greatest = 0;   // the branches can hold the chain up (the compressor, the selection): the top priority
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    for (cudaStream_t& s : br_)
        if (cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest) != cudaSuccess) {
            err = "deepseek41: cannot create the attention's streams";
            return false;
        }
    for (cudaEvent_t& e : br_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create the attention's events";
            return false;
        }
    // the conversation's region: every own layer's ring, the kv-source layers' compressor state, the positions and the
    // session's own bytes, carved from one fixed region of the pool (a region maps whole allocation granules)
    const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint8_t* fixed = static_cast<uint8_t*>(fixed_.add_fixed(fixed_bytes(m_, card_, extra_fixed), err));
    if (!fixed) return false;
    const auto carve = [&](uint64_t b) {
        uint8_t* p = fixed;
        fixed += aligned(b);
        return p;
    };
    dpos_ = (int32_t*) carve((uint64_t) nl * kPosStride * 4);
    extra_ = extra_fixed ? carve(extra_fixed) : nullptr;
    ring_.assign((size_t) nl, nullptr);
    comp_kv_.assign((size_t) nl, nullptr);
    comp_ik_.assign((size_t) nl, nullptr);
    pk_.resize((size_t) nl);
    st_kv_.assign((size_t) nl, nullptr);
    st_sc_.assign((size_t) nl, nullptr);
    cws_l_.assign((size_t) nl, nullptr);
    for (int il = 0; il < nl; ++il) {
        if (card_ == 1 && il == m_.mirrored()) {   // lab: the copy of the first card's last caches (mirror_rows)
            const int ratio = g_.compress_ratio[(size_t) il];
            const int64_t cap = (int64_t) ctx_ / ratio + 1;
            comp_kv_[il] = static_cast<uint8_t*>(pk_[il].add(lat_b_, cap, err));
            comp_ik_[il] = comp_kv_[il] ? static_cast<uint8_t*>(pk_[il].add(idx_b_, cap, err)) : nullptr;
            if (!comp_ik_[il]) return false;
        }
        if (m_.card_of(il) != card_) continue;   // a card allocates only the layers it runs (and its streams above)
        // the ring and the compressor's state live with the conversation (fixed regions of the pool)
        ring_[il] = carve((uint64_t) kWindowSlots * win_row_bytes(fmt_));
        if (g_.compress_ratio[(size_t) il] && kv_source(il) == il) {
            const int ratio = g_.compress_ratio[(size_t) il];
            // the caches reserve the address range of the whole context and are backed from the model's KV pool as
            // positions arrive, a row at a time (a layer's PooledKv counts its rows)
            const int64_t cap = (int64_t) ctx_ / ratio + 1;
            comp_kv_[il] = static_cast<uint8_t*>(pk_[il].add(lat_b_, cap, err));
            comp_ik_[il] = comp_kv_[il] ? static_cast<uint8_t*>(pk_[il].add(idx_b_, cap, err)) : nullptr;
            if (!comp_ik_[il]) return false;
            st_kv_[il] = (float*) carve((uint64_t) ratio * kLatent * 4);
            st_sc_[il] = (float*) carve((uint64_t) ratio * kLatent * 4);
            cws_l_[il] = carve(compress_workspace_bytes());
        }
    }
    float tab[kRopePairs];
    rope_freq_table(RopeParams{}, tab);
    if (!alloc((void**) &freq_[0], sizeof(tab))) return oom(err);
    basalt::core::device_copy(freq_[0], tab, sizeof(tab), cudaMemcpyHostToDevice);
    rope_freq_table(RopeParams{g_.comp_rope_base, 1.f / g_.yarn_factor, 1.f, g_.yarn_beta_fast, g_.yarn_beta_slow,
                               g_.yarn_orig_ctx}, tab);
    if (!alloc((void**) &freq_[1], sizeof(tab))) return oom(err);
    basalt::core::device_copy(freq_[1], tab, sizeof(tab), cudaMemcpyHostToDevice);
    rope_[0] = rope_table_window();
    rope_[1] = rope_table_compressed(g_.comp_rope_base, g_.yarn_factor, g_.yarn_beta_fast, g_.yarn_beta_slow, g_.yarn_orig_ctx);

    const size_t max_rows = (size_t) ctx_ + 1;
    if (!shared_scratch() || !shared_iws(indexer_workspace_bytes((int) max_rows))) return oom(err);
    if (cudaHostAlloc((void**) &h_pos_, (size_t) nl * kPosStride * 4, cudaHostAllocPortable) != cudaSuccess) return oom(err);
    return true;
}

// The card's shared scratch (CardScratch), made by the first session's ops on the card.
bool KernelOps::shared_scratch() {
    std::shared_ptr<void>& w = m_.ops_scratch(card_);
    if (!w) {
        auto c = std::make_shared<CardScratch>();
        c->dev = dev_;
        const int R = m_.batch_rows();
        const size_t xq = std::max<size_t>({kernels::native_q8_1_bytes(kAttnEmbd, R), attn_out_scratch_bytes(R), 1 << 16});
        const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        if (!c->alloc(&c->xq, xq) || !c->alloc(&c->xq2, std::max<size_t>(q_path_scratch_bytes(R), 1 << 16)) ||
            !c->alloc((void**) &c->kvraw, (size_t) R * kLatent * 4) || !c->alloc((void**) &c->qr, (size_t) R * kAttnQRank * 4) ||
            !c->alloc((void**) &c->q, (size_t) R * kAttnHeads * kAttnHeadDim * 4) ||
            !c->alloc((void**) &c->attn, (size_t) R * kAttnHeads * kAttnHeadDim * 4) ||
            !c->alloc((void**) &c->oa, attn_out_scratch_floats(R) * 4) ||
            !c->alloc((void**) &c->mws, (sparse_mqa_workspace_floats(kMaxT, kTopK) + 64) * 4) ||
            !c->alloc(&c->cws, compress_workspace_bytes()) || !c->alloc((void**) &c->ids, (size_t) R * kTopK * 4) ||
            !c->alloc((void**) &c->idn, (size_t) R * 4) || !c->alloc((void**) &c->cand, (size_t) R * kMaxCandBlocks * 4) ||
            !c->alloc((void**) &c->cand_n, (size_t) R * 4) || !c->alloc((void**) &c->wpos, (size_t) R * 4) ||
            !c->alloc((void**) &c->sh_g, (size_t) nf * R * 4) || !c->alloc((void**) &c->sh_u, (size_t) nf * R * 4) ||
            !c->alloc((void**) &c->sh_h, (size_t) nf * R * 4) || !c->alloc(&c->sh_q1, kernels::native_q8_1_bytes(kAttnEmbd, R)) ||
            !c->alloc(&c->sh_q2, kernels::native_q8_1_bytes(nf, R)))
            return false;
        if (const int rank = g_.adapter_rank; rank > 0) {
            namespace ka = kernels::adapter;
            if (!c->alloc((void**) &c->ad_rows, (size_t) R * 4) || !c->alloc((void**) &c->ad_z[0], ka::scratch_floats(2, R * kHcMult, rank) * 4) ||
                !c->alloc((void**) &c->ad_z[1], ka::scratch_floats(1, R, rank) * 4) || !c->alloc((void**) &c->ad_z[2], ka::scratch_floats(1, R, rank) * 4))
                return false;
        }
        cudaMemset(c->ids, 0xff, (size_t) R * kTopK * 4);
        w = c;
    }
    sc_ = std::static_pointer_cast<CardScratch>(w);
    xq_ = sc_->xq;
    xq2_ = sc_->xq2;
    cws_ = sc_->cws;
    kvraw_ = sc_->kvraw;
    qr_ = sc_->qr;
    q_ = sc_->q;
    attn_ = sc_->attn;
    oa_ = sc_->oa;
    mws_ = sc_->mws;
    ids_ = sc_->ids;
    idn_ = sc_->idn;
    cand_ = sc_->cand;
    cand_n_ = sc_->cand_n;
    sh_g_ = sc_->sh_g;
    sh_u_ = sc_->sh_u;
    sh_h_ = sc_->sh_h;
    sh_q1_ = sc_->sh_q1;
    sh_q2_ = sc_->sh_q2;
    return true;
}

void KernelOps::stage_adapters(std::span<const int32_t> rows, void* stream) {
    adapted_ = std::any_of(rows.begin(), rows.end(), [](int32_t a) { return a >= 0; });
    if (adapted_) put_words(rows.data(), sc_->ad_rows, (int) rows.size(), stream);
}

void KernelOps::adapt(int il, std::initializer_list<std::pair<At, float*>> to, const float* x, int rows, int region, void* stream) {
    if (!adapted_) return;
    const adapter::Bank& bank = *m_.adapters();
    std::vector<adapter::Step> steps;
    for (const auto& [at, y] : to) steps.push_back({place_of(il, at), y, bank.places().list[(size_t) place_of(il, at)].out});
    const int streams = to.begin()->first == At::Stream ? kHcMult : 1;
    adapter::window(bank, dev_, steps, x, adapter::Num::F32, adapter::Num::F32, rows * streams, sc_->ad_rows, sc_->ad_z[region], stream, streams);
}

void KernelOps::adapt_chunk(int il, At at, const float* x, float* y, int64_t rows, void* stream) {
    if (!adapts_chunk(il, at)) return;
    const adapter::Place& p = m_.adapters()->places().list[(size_t) place_of(il, at)];
    if (at == At::Stream) rows *= kHcMult;
    const int64_t most = batch_ ? kAttnBatchRows : m_.batch_rows();
    for (int64_t t = 0; t < rows; t += most) {
        const adapter::Step s{place_of(il, at), y + t * p.out, p.out};
        adapter::chunk(*m_.adapters(), dev_, adapter_, {&s, 1}, x + t * p.in, adapter::Num::F32, adapter::Num::F32, std::min(most, rows - t),
                       batch_ ? batch_->adapter_scratch() : sc_->ad_z[2], stream);
    }
}

size_t KernelOps::cache_bytes(int64_t positions) const {
    size_t total = 0;
    each_cache(positions, [&](uint8_t*, uint64_t bytes) { total += bytes; });
    return total;
}

// A checkpoint carries the window ring and the unfinished compressor group.
// Only complete rows below `positions` belong to the prefix (the spare row in
// cache_rows may already contain tokens from the source slot's next turn).
// Ordering: `src_stream` is synchronized before copying and `dst_stream` is
// drained before returning so neither slot races on the copied rows.
bool KernelOps::copy_prefix(const LayerOps& from, int64_t positions, void* src_stream, void* dst_stream, std::string& err) {
    const auto* src = dynamic_cast<const KernelOps*>(&from);
    if (!src || src == this || &src->m_ != &m_ || src->card_ != card_ || positions <= 0 ||
        positions > src->backed_positions_ || positions > backed_positions_) {
        err = "deepseek41: invalid slot prefix copy geometry";
        return false;
    }
    core::OnDevice here(dev_);
    cudaError_t ce = cudaStreamSynchronize((cudaStream_t) src_stream);
    if (ce != cudaSuccess) {
        err = std::string("deepseek41: copy_prefix src sync: ") + cudaGetErrorString(ce);
        return false;
    }
    const auto st = (cudaStream_t) dst_stream;
    for (size_t il = 0; il < pk_.size(); ++il) {
        if (pk_[il].empty()) continue;
        const uint64_t rows = (uint64_t) positions / (uint64_t) g_.compress_ratio[il];
        if (!rows) continue;
        ce = cudaMemcpyAsync(comp_kv_[il], src->comp_kv_[il], rows * lat_b_, cudaMemcpyDeviceToDevice, st);
        if (ce != cudaSuccess) {
            err = std::string("deepseek41: copy_prefix comp_kv: ") + cudaGetErrorString(ce);
            break;
        }
        ce = cudaMemcpyAsync(comp_ik_[il], src->comp_ik_[il], rows * idx_b_, cudaMemcpyDeviceToDevice, st);
        if (ce != cudaSuccess) {
            err = std::string("deepseek41: copy_prefix comp_ik: ") + cudaGetErrorString(ce);
            break;
        }
    }
    // Drain even a partial copy before either session can run again.
    const cudaError_t se = cudaStreamSynchronize(st);
    if (ce != cudaSuccess) return false;
    if (se != cudaSuccess) {
        err = std::string("deepseek41: copy_prefix dst sync: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

// Each kv-source layer as a K/V entry: its latents and index keys by row, a row being `ratio` cells, tagged with
// the rows' format.
bool KernelOps::save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) {
    core::OnDevice here(dev_);
    cudaStreamSynchronize((cudaStream_t) stream);
    kv.clear();
    for (int il = 0; il < g_.n_layers; ++il) {
        if (pk_[(size_t) il].empty()) continue;
        const int64_t ratio = g_.compress_ratio[(size_t) il];
        if (lat_b_ % (uint64_t) ratio || idx_b_ % (uint64_t) ratio) {
            err = "deepseek41: compress ratio " + std::to_string(ratio) + " does not divide a cache row";
            return false;
        }
        const uint64_t rows = ctxp::cache_rows(positions, (int) ratio);
        core::ConversationKv k;
        k.format = ctxp::cell_format(fmt_);
        k.page_size = ratio;
        k.cells = (int64_t) rows * ratio;
        k.k.resize_for_overwrite(rows * lat_b_);
        k.v.resize_for_overwrite(rows * idx_b_);
        const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return basalt::core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        if (!down(comp_kv_[(size_t) il], k.k) || !down(comp_ik_[(size_t) il], k.v)) {
            err = "deepseek41: reading a cache back failed";
            return false;
        }
        kv.push_back(std::move(k));
    }
    return true;
}

bool KernelOps::restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) {
    core::OnDevice here(dev_);
    cudaStreamSynchronize((cudaStream_t) stream);
    size_t i = 0;
    for (int il = 0; il < g_.n_layers; ++il) {
        if (pk_[(size_t) il].empty()) continue;
        if (i >= kv.size() || kv[i].page_size != g_.compress_ratio[(size_t) il] || kv[i].format != ctxp::cell_format(fmt_)) {
            err = "deepseek41: a parked conversation has other caches";
            return false;
        }
        const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from) {
            return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
                return basalt::core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        if (!up(comp_kv_[(size_t) il], kv[i].k) || !up(comp_ik_[(size_t) il], kv[i].v)) {
            err = "deepseek41: writing a cache back failed";
            return false;
        }
        ++i;
    }
    return true;
}

size_t KernelOps::turn_bytes() const {
    const size_t ring_b = (size_t) kWindowSlots * win_row_bytes(fmt_);
    size_t total = 0;
    for (size_t il = 0; il < ring_.size(); ++il) {
        if (ring_[il]) total += ring_b;
        if (st_kv_[il]) total += 2 * (size_t) g_.compress_ratio[il] * kLatent * 4;
    }
    return total;
}

void KernelOps::turn_regions(std::vector<core::DeviceRegion>& out) const {
    const size_t ring_b = (size_t) kWindowSlots * win_row_bytes(fmt_);
    for (size_t il = 0; il < ring_.size(); ++il) {
        if (ring_[il]) out.push_back({ring_[il], ring_b});
        if (st_kv_[il]) {
            const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
            out.push_back({st_kv_[il], n});
            out.push_back({st_sc_[il], n});
        }
    }
}

void KernelOps::reset() {
    win_n_ = 0, undo_n_ = 0;
    if (fixed_.backed() < 1) return;   // unmapped: its first position maps it zeroed
    core::OnDevice here(dev_);   // the memsets name no device: they stand where the card's state lives
    for (size_t il = 0; il < st_kv_.size(); ++il) {
        if (!st_kv_[il]) continue;
        const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
        cudaMemset(st_kv_[il], 0, n);
        cudaMemset(st_sc_[il], 0, n);
    }
}

bool KernelOps::attention_batch(int il, int64_t pos0, int n_tokens, const int32_t*, const float* x, float* out, int,
                     void* stream, std::string& err) {
    if (!ensure_positions(pos0 + n_tokens, err) || !batch_open(err)) return false;
    batch_->part(0, 0, caches());
    return batch_->run(il, pos0, n_tokens, x, out, stream, err);
}

bool KernelOps::attention_part(LayerOps& lead, int part, int r0, int il, int64_t pos0, int n_tokens, const float* x, float* out, void* stream, std::string& err) {
    auto& l = static_cast<KernelOps&>(lead);
    if (!ensure_positions(pos0 + n_tokens, err) || !l.batch_open(err)) return false;
    l.batch_->part(part, r0, caches());
    return out != nullptr ? l.batch_->run(il, pos0, n_tokens, x, out, stream, err) : l.batch_->compress_only(il, pos0, n_tokens, x, stream, err);
}

std::string KernelOps::lab_state(int64_t positions) {
    core::OnDevice here(dev_);
    cudaDeviceSynchronize();
    std::string out;
    std::vector<uint8_t> h;
    const auto sum = [&](const void* dev, size_t bytes) -> unsigned {
        if (dev == nullptr || bytes == 0) return 0;
        h.resize(bytes);
        if (cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        uint64_t x = 14695981039346656037ull;
        for (uint8_t b : h) x = (x ^ b) * 1099511628211ull;
        return (unsigned) (x >> 40);
    };
    for (size_t il = 0; il < ring_.size(); ++il) {
        if (!ring_[il]) continue;
        const int ratio = g_.compress_ratio[il];
        const size_t rows = pk_[il].empty() || ratio < 1 ? 0 : (size_t) (positions / ratio), state = st_kv_[il] ? (size_t) ratio * kLatent * 4 : 0;
        char b[120];
        if (const char* path = std::getenv("LAB_STATE"); path != nullptr && std::getenv("LAB_STATE_RAW") != nullptr) {   // the window's rows as they stand: [layer][rows][row bytes]
            sum(ring_[il], (size_t) std::min<int64_t>(positions, kWindowSlots) * win_row_bytes(fmt_));
            if (std::FILE* const f = std::fopen((std::string(path) + "." + std::to_string(positions) + "." + std::to_string(card_) + ".raw").c_str(), il == (size_t) m_.tier_lo(card_) ? "wb" : "ab"); f != nullptr) {
                std::fwrite(h.data(), 1, h.size(), f);
                std::fclose(f);
            }
        }
        std::snprintf(b, sizeof b, " %zu:%06x/%06x/%06x", il, sum(ring_[il], (size_t) std::min<int64_t>(positions, kWindowSlots) * win_row_bytes(fmt_)),
                      rows ? sum(comp_kv_[il], rows * lat_b_) ^ sum(comp_ik_[il], rows * idx_b_) : 0u, state ? sum(st_kv_[il], state) ^ sum(st_sc_[il], state) : 0u);
        out += b;
    }
    return out;
}

AttnCaches KernelOps::caches() {
    AttnCaches c;
    c.ring = &ring_;
    c.comp_kv = &comp_kv_;
    c.comp_ik = &comp_ik_;
    c.st_kv = &st_kv_;
    c.st_sc = &st_sc_;
    c.format = fmt_;
    c.freq[0] = freq_[0];
    c.freq[1] = freq_[1];
    c.rope = rope_;
    c.adapter = &adapter_;
    return c;
}

bool KernelOps::open_batch(int max_tokens, std::string& err) {
    close_batch();
    core::OnDevice here(dev_);   // the batch attention's workspaces live on this card
    const AttnCaches c = caches();
    auto& shared = m_.shared_attn_batch(card_);
    int& shared_cap = m_.shared_attn_batch_cap(card_);
    const bool cacheable = prefillp::attn_batch_cacheable(max_tokens);
    const bool shared_idle = !shared || shared.use_count() == 1;
    if (cacheable && shared && shared_idle && shared_cap >= max_tokens) {
        shared->rebind(c);
        batch_ = shared;
        return true;
    }
    if (shared && shared_idle) {
        shared.reset();
        shared_cap = 0;
    }
    std::shared_ptr<AttnBatch> fresh = make_attn_batch(m_, c, max_tokens, ctx_, err);
    if (!fresh) return false;
    if (cacheable && !shared) {
        shared = fresh;
        shared_cap = max_tokens;
    }
    batch_ = std::move(fresh);
    return true;
}

void KernelOps::close_batch() {
    core::OnDevice here(dev_);
    const bool owned_shared = batch_ && batch_ == m_.shared_attn_batch(card_);
    if (batch_) batch_->detach();
    batch_.reset();
    if (owned_shared && !m_.shared_prefill()) {
        m_.shared_attn_batch(card_).reset();
        m_.shared_attn_batch_cap(card_) = 0;
    }
}

bool KernelOps::batch_open(std::string& err) const {
    if (!batch_) err = "deepseek41: the batched attention runs only inside a prompt read";
    return batch_ != nullptr;
}

bool KernelOps::stage_token(int64_t pos, int T, void* stream, std::string& err) {
    core::OnDevice here(dev_);   // the sync and the tier's reclaim below stand on this card
    if (pos + T > ctx_) {
        err = "deepseek41: the position exceeds the context (" + std::to_string(ctx_) + " tokens)";
        return false;
    }
    if (!ensure_positions(pos + T, err)) return false;
    if (lent_here_) {
        // the caches took the tier's slots: what is left above the reserve goes back to it now, as no prompt path
        // closes after a short read
        lent_here_ = false;
        std::string e;
        cudaDeviceSynchronize();
        if (!tier_->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tier_->grow();
    }
    if (!ensure_tier(err)) return false;
    commit_window(pos, stream);
    if (T > 1 || as_window_) {
        win_pos0_ = pos;
        win_n_ = T;
    }
    return stage_positions(pos, T, stream);
}

bool KernelOps::commit_unjudged(void* stream) {
    undo_n_ = 0;
    if (win_n_ < 2) return true;   // its one row is the text's: the next window's start takes it in
    core::OnDevice here(dev_);
    const auto compressing = [&](int il) { return m_.card_of(il) == card_ && g_.compress_ratio[(size_t) il] && kv_source(il) == il; };
    if (undo_ws_.empty()) {
        int n = 0;
        for (int il = 0; il < g_.n_layers; ++il) n += compressing(il);
        const size_t floats = (size_t) 2 * kMaxT * kLatent;
        void* mem = nullptr;
        if (n == 0 || cudaMalloc(&mem, (size_t) n * floats * 4 + kMaxT * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        allocs_.push_back(mem);
        undo_ws_.assign((size_t) g_.n_layers, nullptr);
        float* at = (float*) mem;
        for (int il = 0; il < g_.n_layers; ++il)
            if (compressing(il)) undo_ws_[(size_t) il] = at, at += floats;
        undo_pos_ = (int32_t*) at;
    }
    const size_t rows = (size_t) win_n_ * kLatent * 4;
    for (int il = 0; il < g_.n_layers; ++il) {
        if (undo_ws_[(size_t) il] == nullptr) continue;
        const float* const ws = (const float*) cws_l_[(size_t) il];
        if (cudaMemcpyAsync(undo_ws_[(size_t) il], ws, rows, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess) return false;
        if (g_.compress_ratio[(size_t) il] > 1 &&
            cudaMemcpyAsync(undo_ws_[(size_t) il] + kMaxT * kLatent, ws + kMaxT * kLatent, rows, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess)
            return false;
    }
    const int n = win_n_;
    const int64_t at = win_pos0_;
    commit_window(at + n, stream);
    undo_n_ = n, undo_pos0_ = at;
    return true;
}

void KernelOps::commit_window(int64_t next_pos, void* stream) {
    if (undo_n_ > 0) {   // lab: the window before the last one was taken in whole; now it is judged
        const int64_t kept = next_pos - undo_pos0_;
        const bool whole = kept >= undo_n_;
        undo_n_ = 0;
        if (!whole) {   // the state holds the last rows of a group: those that stayed are written once more, and the window staged behind them never was
            win_n_ = 0;
            if (kept < 1) return;
            int32_t at[kMaxT];
            for (int i = 0; i < (int) kept; ++i) at[i] = (int32_t) (undo_pos0_ + i);
            put_words(at, undo_pos_, (int) kept, stream);
            for (int il = 0; il < g_.n_layers; ++il)
                if (undo_ws_[(size_t) il] != nullptr) compress_window_commit(compress_args(il), undo_pos_, (int) kept, undo_ws_[(size_t) il], stream);
            return;
        }
    }
    if (!win_n_) return;
    const int q = (int) std::clamp<int64_t>(next_pos - win_pos0_, 0, win_n_);
    win_n_ = 0;
    for (int il = 0; il < g_.n_layers; ++il)
        if (m_.card_of(il) == card_ && g_.compress_ratio[(size_t) il] && kv_source(il) == il)
            compress_window_commit(compress_args(il), dpos_ + il * kPosStride, q, cws_l_[il], stream);
}

bool KernelOps::attention_window(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    if (T > staged_T_) {
        err = "deepseek41: window attention called for a window that was not staged";
        return false;
    }
    return attn_impl(il, T, x, out, stream, err);
}

// Backs the compressed caches up to `positions` from the model's KV pool: refused, with nothing changed, when the pool
// is short (kv_pool_short). When the card is full the expert tier gives back its loan of spare slots and the mapping is
// tried again; when that is not enough (a step maps a granule on every layer at once) it lends all its slots, as a long
// prompt read does, and stage_token takes back what is left.
bool KernelOps::ensure_positions(int64_t positions, std::string& err) {
    pool_short_ = false;
    if (positions <= backed_positions_) return true;
    if (positions > ctx_) {
        err = "deepseek41: the position exceeds the context (" + std::to_string(ctx_) + " tokens)";
        return false;
    }
    core::OnDevice here(dev_);   // the mappings and the tier's slots are the card's own
    core::SharedKvPool& pool = m_.kv_pool(card_);
    uint64_t need = 0;
    {
        need = fixed_.growth(1);
        for (int il = 0; il < g_.n_layers; ++il)
            if (!pk_[(size_t) il].empty()) need += pk_[(size_t) il].growth(rows_of(il, positions));
        const std::lock_guard<std::mutex> lk(pool.mu);
        if (need > pool.pool.free()) {
            pool_short_ = true;
            err = "deepseek41: the KV pool has no room for " + std::to_string(positions) + " positions in this session (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::string e;
        bool ok = true;
        const uint64_t keep = tier_ ? tier_->free_floor() : 0;
        if (fixed_.backed() < 1) {
            bool refused = false;
            ok = fixed_.back(1, pool, nullptr, refused, e, keep);
            if (!ok) pool_short_ = refused || fixed_.out_of_memory();
            if (!fixed_.usable()) { err = e; return false; }
        }
        for (int il = 0; il < g_.n_layers && ok; ++il) {
            if (pk_[(size_t) il].empty()) continue;
            bool refused = false;
            ok = pk_[(size_t) il].back(rows_of(il, positions), pool, nullptr, refused, e, keep);
            if (!ok) pool_short_ = refused || pk_[(size_t) il].out_of_memory();
            if (!pk_[(size_t) il].usable()) { err = e; return false; }
        }
        if (ok) {
            pool_short_ = false;
            backed_positions_ = positions;
            return true;
        }
        if (attempt == 0 && tier_) {
            cudaDeviceSynchronize();
            tier_->shrink();
            continue;
        }
        if (attempt == 1 && tier_ && tier_->partial_lend() && need > 0) {
            const int64_t before = tier_->slots();
            cudaDeviceSynchronize();
            if (tier_->lend(need)) {
                if (tier_->slots() < before) {
                    lent_here_ = true;
                    basalt::log::warn("basalt deepseek41", "the compressed caches borrowed VRAM tier slots at %lld positions",
                                      (long long) positions);
                }
                continue;
            }
        }
        if (attempt <= 2 && tier_) {
            const int64_t before = tier_->slots();
            cudaDeviceSynchronize();
            tier_->lend_all();
            if (tier_->slots() < before) {   // a prompt path that lent the tier on purpose keeps it
                lent_here_ = true;
                basalt::log::warn("basalt deepseek41", "the compressed caches took the VRAM tier's slots at %lld positions",
                                  (long long) positions);
            }
            attempt = 2;
            continue;
        }
        err = "deepseek41: not enough free device memory for a context of " + std::to_string(positions) +
              " tokens (" + e + "); a smaller --max-context leaves more for the expert tier";
        return false;
    }
    return false;
}

uint64_t KernelOps::fixed_bytes(const DsModel& m, int card, uint64_t extra_fixed) {
    const Geometry& g = m.geo();
    const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint64_t b = aligned((uint64_t) g.n_layers * kPosStride * 4) + aligned(extra_fixed);
    for (int il = 0; il < g.n_layers; ++il) {
        if (m.card_of(il) != card) continue;
        b += aligned((uint64_t) kWindowSlots * win_row_bytes(m.cache_format()));
        if (g.compress_ratio[(size_t) il] && kv_source(il) == il)
            b += 2 * aligned((uint64_t) g.compress_ratio[(size_t) il] * kLatent * 4) + aligned(compress_workspace_bytes());
    }
    return b;
}

core::KvFloorShape DsModel::kv_floor_shape(int card) const {
    const Geometry& g = geo();
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t fixed = KernelOps::fixed_bytes(*this, card, session_rows_bytes(card));
    const uint64_t lat_b = ctxp::latent_row_bytes(cache_format()), idx_b = ctxp::index_row_bytes(cache_format());
    std::vector<int> ratios;   // the card's kv-source layers: their caches' rows over the whole context
    for (int il = 0; il < g.n_layers; ++il)
        if (keeps_cache(card, il)) ratios.push_back(g.compress_ratio[(size_t) il]);
    const int64_t ctx = context();
    core::KvFloorShape s;
    s.label = cards() > 1 ? "CUDA" + std::to_string(card_device(card)) : std::string();
    s.plan.slots = sessions();
    s.plan.context = ctx;
    s.plan.conv = [=](int64_t p) {
        uint64_t n = core::kv_pages(fixed, gran);
        for (const int r : ratios) {
            const uint64_t rows = std::min<uint64_t>(ctxp::cache_rows(p, r), (uint64_t) (ctx / r + 1));
            n += core::kv_pages(rows * lat_b, gran) + core::kv_pages(rows * idx_b, gran);
        }
        return n;
    };
    // the expert tier, opened after the floor, keeps its least placement beside the staging the session makes first
    s.after = session_bytes() + core::ExpertTier::least_free(tier_spec(card), tier_reserve(card));
    return s;
}

// lab: LAB_CUT behind the last kv source. A window's or a chunk's rows of its caches leave the first card (`out`) into pinned memory and enter the second one's copy of them, in the streams' order.
bool KernelOps::mirror_rows(bool out, int64_t pos, int n, uint8_t*& host, void* stream, std::string& err) {
    const int s = m_.mirrored();
    if (s < 0 || n < 1) return true;
    const uint64_t ratio = (uint64_t) g_.compress_ratio[(size_t) s], r0 = (uint64_t) pos / ratio, rows = (uint64_t) (pos + n - 1) / ratio - r0 + 1;
    const auto st = (cudaStream_t) stream;
    for (int q = 0; q < 2; ++q) {
        const uint64_t b = q ? idx_b_ : lat_b_;
        uint8_t* const dev = (q ? comp_ik_ : comp_kv_)[(size_t) s] + r0 * b;
        if (cudaMemcpyAsync(out ? host : dev, out ? dev : host, rows * b, out ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, st) != cudaSuccess) {
            err = "deepseek41: the last cache's rows did not cross the cut";
            return false;
        }
        host += rows * b;
    }
    return true;
}

// The candidate lists that the first card's last index source left for `rows` rows, which end at position `end`: `ids` [rows][kMaxCandBlocks] and their lengths. No list is longer than the blocks there are.
bool mirror_lists(bool out, int32_t* ids, int32_t* n, int rows, int64_t end, uint8_t*& host, void* stream, std::string& err) {
    const size_t wide = (size_t) std::min<int64_t>(kMaxCandBlocks, end / IndexerArgs{}.block_size + 2) * 4, pitch = (size_t) kMaxCandBlocks * 4;
    const auto st = (cudaStream_t) stream;
    const cudaMemcpyKind kind = out ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    if (cudaMemcpyAsync(out ? (void*) host : n, out ? (const void*) n : host, (size_t) rows * 4, kind, st) != cudaSuccess ||
        cudaMemcpy2DAsync(out ? (void*) (host + (size_t) rows * 4) : ids, out ? wide : pitch, out ? (const void*) ids : host + (size_t) rows * 4, out ? pitch : wide, wide, (size_t) rows, kind, st) != cudaSuccess) {
        err = "deepseek41: the candidate lists did not cross the cut";
        return false;
    }
    host += (size_t) rows * (4 + wide);
    return true;
}

bool KernelOps::mirror_window_lists(bool out, int rows, int64_t end, uint8_t*& host, void* stream, std::string& err) {
    return m_.mirrored() < 0 || mirror_lists(out, sc_->cand, sc_->cand_n, rows, end, host, stream, err);
}

bool KernelOps::mirror_chunk_lists(bool out, int rows, int64_t end, uint8_t*& host, void* stream, std::string& err) {
    int32_t *ids = nullptr, *n = nullptr;
    if (m_.mirrored() < 0) return true;
    if (!batch_open(err)) return false;
    batch_->lists(ids, n);
    return mirror_lists(out, ids, n, rows, end, host, stream, err);
}

void KernelOps::trim_to(int64_t keep) {
    if (keep >= backed_positions_) return;
    core::OnDevice here(dev_);
    for (int il = 0; il < g_.n_layers; ++il)
        if (!pk_[(size_t) il].empty()) pk_[(size_t) il].trim(keep > 0 ? rows_of(il, keep) : 0, m_.kv_pool(card_));
    if (keep <= 0) fixed_.trim(0, m_.kv_pool(card_));
    backed_positions_ = keep;
}

uint64_t KernelOps::kv_backing() const {
    uint64_t n = fixed_.backing();
    for (const core::PooledKv& p : pk_) n += p.backing();
    return n;
}

uint64_t KernelOps::kv_pool_held() const {
    uint64_t n = fixed_.pool_held();
    for (const core::PooledKv& p : pk_) n += p.pool_held();
    return n;
}

uint64_t KernelOps::kv_growth(int64_t positions) const {
    if (positions <= backed_positions_) return 0;
    uint64_t n = fixed_.growth(1);
    for (int il = 0; il < g_.n_layers; ++il)
        if (!pk_[(size_t) il].empty()) n += pk_[(size_t) il].growth(rows_of(il, positions));
    return n;
}

bool KernelOps::stage_positions(int64_t pos0, int T, void* stream) {
    for (int il = 0; il < g_.n_layers; ++il) {
        const int ratio = g_.compress_ratio[(size_t) il];
        int32_t* h = h_pos_ + il * kPosStride;
        for (int t = 0; t < T; ++t) {
            const int32_t p32 = (int32_t) (pos0 + t);
            const int32_t start = std::max<int32_t>(0, p32 - (kWindow - 1));
            h[t] = p32;
            h[kMaxT + t] = start;
            h[2 * kMaxT + t] = p32 - start + 1;
            h[3 * kMaxT + t] = ratio ? (p32 + 1) / ratio : 0;
        }
    }
    cudaMemcpyAsync(dpos_, h_pos_, (size_t) g_.n_layers * kPosStride * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    staged_pos_ = pos0;
    staged_T_ = T;
    return true;
}

bool KernelOps::attention(int il, int64_t pos, int32_t token, const float* x, float* out, void* stream,
               std::string& err) {
    (void) token;
    if (staged_pos_ != pos || staged_T_ != 1) {
        err = "deepseek41: attention called for a position that was not staged";
        return false;
    }
    return attn_impl(il, 1, x, out, stream, err);
}

std::unique_ptr<LayerOps> make_kernel_ops(const DsModel& model, std::string& err, int card, uint64_t extra_fixed) {
    auto o = std::make_unique<KernelOps>(model, card);
    if (!o->init(extra_fixed, err)) return nullptr;
    return o;
}

uint64_t DsModel::session_bytes() const { return staged_bytes(expert_staging(*this)); }

uint64_t DsModel::slot_buffer_bytes(int) const { return 2 * core::cuda_malloc_bytes(sizeof(float) * kRopePairs); }   // KernelOps::init's freq_

core::ExpertTier::Reserve DsModel::tier_reserve(int card) const {
    const prefillp::Dims d = prompt_dims();
    // lab: LAB_MODULE_ROOM=MiB is kept instead (after every kernel has loaded nearly all of the room is still free); LAB_VHEAD=1 adds the
    // verify head's copy on the head card
    static const char* const lab_room = std::getenv("LAB_MODULE_ROOM");
    uint64_t mod_room = lab_room != nullptr ? (uint64_t) std::atoll(lab_room) << 20 : d.stq_dq_bytes > 0 ? kStqModuleRoom : kModuleRoom;
    if (lab_vhead() && card == head_card()) mod_room += 224ull << 20;
    if (core::ExpertTier::lab_ghost()) mod_room += (uint64_t) core::ExpertTier::lab_guests() * d.expert_blob_bytes;
    // lab: LAB_CTX_ROOM=N: only the caches of N positions stay free from the start. A conversation that grows past them takes the
    // memory from the tier's copies then (ensure_positions), which hold experts until that day
    static const int64_t lab_ctx = [] { const char* v = std::getenv("LAB_CTX_ROOM"); return v != nullptr ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    const uint64_t caches = lab_ctx > 0 && lab_ctx < context() ? context_bytes(card, lab_ctx) : context_bytes(card);
    core::ExpertTier::Reserve r;
    // the caches of one full-context conversation grow into the reserve beside the copies (the slots' caches beside it
    // come from the KV pool as they grow, the tier giving its copies way); a prompt borrows the copies; a card of a
    // split counts only its own layers' caches, and the image encoder opens with the first card's tier alone
    r.copies = caches + mod_room;
    r.caches = caches;
    // beside the homes a prompt keeps the full context's caches and a kHomeChunk chunk, and a shorter prompt (whose
    // caches are small) the largest chunk the context allows
    const uint64_t prompt_room = std::max(caches + prefillp::workspace_bytes(d, prefillp::kHomeChunk),
                                          prefillp::workspace_bytes(d, (int) std::min<int64_t>(prefillp::max_chunk(cards() > 1), context())));
    // the projector's room rides on vision being on as well as the pack carrying one: with vision off the
    // encoder holds no memory of its own at rest -- its image buffers open with the flag alone -- so the homes take
    // the room back and a text-only start plans what it always planned minus the room.
    const uint64_t vision_term = vision_room(card, pack_.vision.bytes, tiers_.vision);
    r.homes = prompt_room + prefillp::ahead_bytes(d) + prefillp::kMargin + mod_room + vision_term;
    r.beside_homes = prefillp::workspace_bytes(d, prefillp::kShortChunk) + prefillp::kShortMargin;
    r.modules = mod_room;
    return r;
}

}  // namespace basalt::models::deepseek41
