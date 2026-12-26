// src/models/hy4flash/model_layout_helpers.inc - layout and tensor size helpers extracted from model.cpp.
#pragma once

namespace {
constexpr uint64_t kGiB = 1ull << 30;
constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;   // ggml's BF16
constexpr std::string_view kRouterSuffix = "ffn_gate_inp.weight";
// CPU uses of a missed expert that earn it a slot on the card
constexpr int kAdmitUses = 2;
// copies a decode window may claim per row (a window's rows route to mostly different experts)
constexpr int kClaimsPerRow = 128;
// tokens after which the lookup counts that choose the main card's victims halve: the experts that recur over hundreds of
// tokens keep their slots through runs of experts that come once (core::ExpertTierSpec::victim_half_life; a prompt clears
// the counts, session.cpp)
constexpr int kVictimHalfLife = 256;
// how many more lookups an admitted miss needs over its victim before promoting (core::ExpertTierSpec::admit_margin)
constexpr int kAdmitMargin = 2;
// The main card's copies by layer (core::ExpertTierSpec::layer_weights) for the 41 layers of 512 experts: the early layers
// route more widely and miss far more often than layers 15, 27 and 31-33. Derived from plain decode routing traces of prose
// and code prompts: per layer, the misses an LRU of each size leaves, priced at what that layer's CPU share costs against the
// MoE's GPU share, and the copies given four at a time where they save the most. The table keeps half of that move
// (0.5 + 0.5 x copies over their mean): the whole of it favours short windows of repeated keys less than the half does.
constexpr float kLayerSlotWeights[41] = {1.380f, 1.420f, 1.410f, 1.310f, 1.195f, 1.155f, 1.080f, 1.195f, 1.065f, 1.195f, 1.295f,
                                         1.025f, 1.165f, 1.240f, 1.065f, 0.725f, 0.940f, 0.785f, 1.040f, 0.925f, 1.265f, 1.010f,
                                         0.910f, 0.800f, 0.995f, 0.925f, 0.840f, 0.725f, 0.770f, 0.925f, 0.870f, 0.725f, 0.725f,
                                         0.725f, 0.870f, 0.785f, 1.010f, 0.825f, 0.925f, 0.810f, 0.940f};
}  // namespace

Hy4Model::Hy4Model() = default;

adapter::Places Hy4Model::places() const {
    const int engram_in = pack_.engram.present ? pack_.engram.n_cols() * pack_.engram.row_values : 0;
    return adapter_places(pack_.geo, pack_.engram.layers, engram_in);
}

size_t Hy4Model::expert_stride() const {
    size_t blob = 0, unit = 16;
    for (const ExpertLayer& el : pack_.experts) {
        blob = std::max<size_t>(blob, el.blob_bytes);
        if (!el.present) continue;
        std::vector<int> types{el.gu_type, el.d_type};
        for (size_t i = 0; i < el.expert_gu_type.size(); ++i) {   // v8: an expert's own types take part too
            types.push_back(el.expert_gu_type[i]);
            types.push_back(el.expert_d_type[i]);
        }
        for (int t : types) {
            const size_t ts = ggml_type_size((ggml_type) t);
            if (ts > 0) unit = std::lcm(unit, ts);
        }
    }
    return (blob + unit - 1) / unit * unit;
}

bool Hy4Model::all_stq_layers() const {
    bool any = false;
    for (const ExpertLayer& e : pack_.experts) {
        if (!e.present) continue;
        any = true;
        if (!layer_is_exl3(e)) return false;
    }
    return any;
}

bool Hy4Model::has_stq_pair1() const {
    if (!has_stq_layers()) return false;
    const Geometry& g = pack_.geo;
    if ((g.n_latent % 128) != 0 || (g.n_ff_exp % 128) != 0) return false;
    for (const ExpertLayer& e : pack_.experts) {
        if (!e.present || !layer_is_exl3(e)) continue;
        if (e.has_per_expert()) {
            for (int i = 0; i < g.n_expert; ++i)
                if (kernels::cpu::stq_pair_supported(e.gu_type_of(i)) &&
                    kernels::cpu::stq_pair_supported(e.d_type_of(i)))
                    return true;
        } else if (kernels::cpu::stq_pair_supported(e.gu_type) && kernels::cpu::stq_pair_supported(e.d_type)) {
            return true;
        }
    }
    return false;
}

bool Hy4Model::all_stq_pair1() const {
    if (!has_stq_layers()) return false;
    const Geometry& g = pack_.geo;
    if ((g.n_latent % 128) != 0 || (g.n_ff_exp % 128) != 0) return false;
    bool any = false;
    for (const ExpertLayer& e : pack_.experts) {
        if (!e.present || !layer_is_exl3(e)) continue;
        any = true;
        if (e.has_per_expert()) {
            for (int i = 0; i < g.n_expert; ++i)
                if (!kernels::cpu::stq_pair_supported(e.gu_type_of(i)) ||
                    !kernels::cpu::stq_pair_supported(e.d_type_of(i)))
                    return false;
        } else if (!kernels::cpu::stq_pair_supported(e.gu_type) || !kernels::cpu::stq_pair_supported(e.d_type)) {
            return false;
        }
    }
    return any;
}

Hy4Model::~Hy4Model() {
    {
        const core::OnDevice on(card_device(head_card()));
        dfly_.reset();
    }
    const core::OnDevice on(device_);
    vis_.release();
    for (int c = 0; c < cards(); ++c) {
        const core::OnDevice dev(card_device(c));
        scratch_[(size_t) c].reset();
        shared_tier_[(size_t) c].tier.reset();
        if (shared_tier_[(size_t) c].h_x) {
            cudaFreeHost(shared_tier_[(size_t) c].h_x);
            shared_tier_[(size_t) c].h_x = nullptr;
        }
        if (shared_tier_[(size_t) c].h_rows) {
            cudaFreeHost(shared_tier_[(size_t) c].h_rows);
            shared_tier_[(size_t) c].h_rows = nullptr;
        }
    }
    for (auto& [name, t] : dev_) {
        void* p = t.q8_planes_base ? (t.q8_planes_row0 == 0 ? t.q8_planes_base : nullptr) : t.ptr;
        if (p) {
            const core::OnDevice dev(t.device >= 0 ? t.device : device_);
            cudaFree(p);
        }
    }
    if (fd_ >= 0) platform::close_fd(fd_);
}

const DevTensor* Hy4Model::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool Hy4Model::embedding_row(int32_t token, float* out) const {
    const int n_embd = geo().n_embd;
    if (token < 0 || (int64_t) token >= geo().n_vocab || n_embd <= 0) return false;
    const uint64_t n = (uint64_t) n_embd;
    if (embd_type_ == kTypeBF16) {
        const uint64_t row_bytes = n * 2;
        if ((uint64_t) token >= embd_.size() / row_bytes) return false;
        const uint16_t* row = reinterpret_cast<const uint16_t*>(embd_.data()) + (uint64_t) token * n;
        for (uint64_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t) row[i] << 16;
            std::memcpy(out + i, &u, 4);
        }
        return true;
    }
    if (embd_type_ != kTypeQ8_0) return false;
    const uint64_t row_bytes = (n / 32) * 34;
    if (row_bytes == 0 || (uint64_t) token >= embd_.size() / row_bytes) return false;
    const uint8_t* row = embd_.data() + (uint64_t) token * row_bytes;
    for (uint64_t b = 0; b < n / 32; ++b) dequantize_q8_0(row + b * 34, out + b * 32);
    return true;
}

core::ExpertTierSpec Hy4Model::tier_spec(int card) const {
    const Geometry& g = pack_.geo;
    const int lo = tier_lo_[(size_t) card], n = tier_n_[(size_t) card];
    core::ExpertTierSpec s;
    s.area = "basalt hy4flash";
    s.name = "hy4flash";
    s.n_layers = n;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;   // the experts run over the latent that routed_down makes
    s.n_ff = g.n_ff_exp;
    for (int l = lo; l < lo + n; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer tl;
        tl.gu_type = e.gu_type;
        tl.d_type = e.d_type;
        tl.offset = e.offset;
        tl.blob_bytes = e.blob_bytes;
        tl.clamp = g.clamp_exp[(size_t) l];
        if (e.has_per_expert()) {   // v8: the expert's own type and place inside the layer (expert_tier.hpp)
            tl.expert_gu_type = e.expert_gu_type;
            tl.expert_up_type = e.expert_gu_type;
            tl.expert_d_type = e.expert_d_type;
            tl.expert_offset = e.expert_off;
            tl.expert_bytes = e.expert_bytes;
        }
        s.layers.push_back(std::move(tl));
    }
    s.path = path_;
    s.fd = fd_;
    s.range = pack_.experts_range;
    if (cards() == 1) {
        s.gpus = gpus_;
    } else {   // the card of a split runs its own tier alone: no peers, its homes on its own device
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.push_back({});
        s.gpus.cards.back().device = card_device(card);
    }
    s.diag_tier_ram = flags_.diag_tier_ram;
    s.diag_tier_vram = flags_.diag_tier_vram;
    s.diag_tier_frozen = flags_.diag_tier_frozen;
    s.route_tail_skip = flags_.route.tail_skip;
    s.route_prior = flags_.route.prior;
    s.vram_reserve_mib = vram_reserve().mib;
    s.kv_floor_bytes = kv_pool_[(size_t) card].reservoir.floor_bytes();   // held before the tier opens (plan)
    s.kv_floor_one_conv = kv_pool_[(size_t) card].floor_one_conv;
    s.peer_reserve_mib = flags_.peer_reserve_mib;
    s.peer_reserves_mib = flags_.peer_reserves_mib;
    s.expert_cache = flags_.expert_cache;
    s.resident_budget = flags_.resident_budget;
    if (cards() == 1) {
        s.pool_workers = flags_.pool_workers;
    } else {   // one CPU worker budget for the split: the machine's full count in ONE pool both tiers join (below)
        const kernels::cpu::PoolAffinity aff =
            flags_.pool_affinity_given ? flags_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)   // the tier specs come in card order; the first one's pool is the shared one
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(flags_.pool_workers, flags_.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
    }
    s.pool_affinity = flags_.pool_affinity;
    s.pool_affinity_given = flags_.pool_affinity_given;
    // the profile ranks the 41 MoE layers; a split card's tier holds a slice of them and takes its slice of the ranking
    s.expert_profile = flags_.expert_profile;
    if (cards() > 1) {
        s.profile_layers = g.n_layers - g.n_dense;
        s.profile_layer_lo = lo - g.n_dense;
    }
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    if (n == 41 && s.n_expert == 512)
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::end(kLayerSlotWeights));
    else if (s.n_expert == 512 && g.n_layers - g.n_dense == 41 && n > 0 && n < 41)   // a split card: its slice of the weights
        s.layer_weights.assign(kLayerSlotWeights + (lo - g.n_dense), kLayerSlotWeights + (lo - g.n_dense) + n);
    s.share_max_tokens = kMaxChunk;
    s.share_stride = expert_stride();
    s.lend_segment = kExpertLendSegment;
    if (cards() == 1 && gpus_.cards.size() <= 1 && !s.diag_tier_frozen) s.segment_homes = true;
    if (has_stq_layers()) {   // the STQ decode's non-evicting fetch slots for cold RAM misses, and the peer card's
        s.fetch_scratch = 24;                 // reserved prefill buffers beside its decode tier (the tier caps them at 10% of its free VRAM)
        s.fetch_spill_hits = gpus_.cards.size() <= 1;   // stage ready pinned RAM hits through non-evicting scratch while spilling
        // StqPeerPrefill's exact footprint on the peer at its largest chunk (2048 rows, 1536x1536): 99,237,440 B
        // beside the chunk's token rows and activations (6208 B per prompt row) -- 288.6 MiB at the 32768-row cap,
        // plus the 64 MiB its open() keeps back for streams and driver overhead: 384 MiB covers the worst chunk.
        s.peer_prefill_reserve_bytes = 384ull << 20;
    }
    if (card == 0) s.host.bytes = [this] { return (engram_ ? engram_->ram_bytes() : 0) + kv_host_bytes_for(-1); };
    return s;
}

uint64_t Hy4Model::kv_host_bytes_for(int card) const {
    if (!kv_host_vmm_) return 0;
    const Geometry& g = pack_.geo;
    int sparse = 0;
    for (int l = 0; l < g.n_layers; ++l)
        sparse += (card < 0 || card_of(l) == card) && !g.swa[(size_t) l];
    return ctxp::host_cache_bytes(ctx_, sparse, kv_row_);
}

// ---- gpu-mode split: the layer split (model/split_hooks.hpp)

namespace {

// The session's row constants (session_bufs.hpp): the rows of one attention step inside a chunk, and the indexer's raw ring.
constexpr int kSplitAttRows = 2048;
constexpr int kSplitRawRing = kSplitAttRows + 16;
constexpr int kSplitSwaStep = 256;   // a window layer's ring beside its window (session_bufs.hpp kSwaStep)
// what a card holds for the forward's row buffers and state whatever its layers (the prompt path halves its chunk until
// the buffers fit, so this is the floor a run needs, not what it spends)
constexpr uint64_t kSplitPromptFloor = 1ull << 30;

/// Makes `dev` the current card while it lives and puts the previous one back on the way out; reads the card wrong, it touches nothing.
class OnDevice {
public:
    explicit OnDevice(int dev) : dev_(dev) {
        got_ = cudaGetDevice(&prev_) == cudaSuccess;
        if (got_ && prev_ != dev_) (void) cudaSetDevice(dev_);
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
    ~OnDevice() { if (got_ && prev_ != dev_) (void) cudaSetDevice(prev_); }

private:
    int prev_ = -1, dev_;
    bool got_ = false;
};

}  // namespace

uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t) {
    if (name == "output.weight" && t.shape.size() == 2) return t.shape[0] * t.shape[1] / 32 * 34;   // a broken pack: the tensor loop says so
    if (name.size() > kRouterSuffix.size() && name.compare(name.size() - kRouterSuffix.size(), kRouterSuffix.size(), kRouterSuffix) == 0 &&
        t.type == kTypeF32)
        return t.bytes / 2;
    return t.bytes;
}

model::SplitSpec Hy4Model::split_spec(const model::GpuCards& c) const {
    const Geometry& g = pack_.geo;
    const int64_t want = req_->max_context > 0 ? req_->max_context : kDefaultContext;
    const int srow = kv_row_bytes(kv_row_);   // a sparse layer's latent row
    const uint64_t pools = (uint64_t) want / ctxp::kPoolSize + 1;
    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = 0;
        for (const auto& [name, t] : pack_.tensors)
            if (model::pack_json::tensor_layer(name) == l) bytes += tensor_dev_bytes(name, t);
        if (g.swa[(size_t) l])
            bytes += (uint64_t) (g.window + kSplitSwaStep) * ctxp::kRowWidth * (cache_f32() ? 4 : 2);   // the window layer's ring
        else
            bytes += (kv_host_vmm_ ? 0 : (uint64_t) want * srow) + pools * ctxp::kPoolRowBytes + 2ull * kSplitRawRing * g.idx_dim * 4;   // caches, pool, raw rings
        s.layer.push_back(bytes);
    }
    // what each card holds whatever its layers: the head side's global tensors and the drafter on card 1, the prompt
    // buffers' floor on both
    uint64_t head_side = 0;
    for (const auto& [name, t] : pack_.tensors)
        if (model::pack_json::tensor_layer(name) < 0 && name != "token_embd.weight" && name != "per_layer_token_embd.weight")
            head_side += tensor_dev_bytes(name, t);
    if (req_ && req_->draft) {   // the drafter rides with the head: count it before dfly_plan allocates it
        uint64_t dfly_b = 0;
        std::string derr;
        if (dfly_weight_bytes(pack_, dfly_b, derr)) head_side += dfly_b;   // a broken meta: dfly_plan refuses it with its words
    }
    s.fixed = {kSplitPromptFloor, kSplitPromptFloor + head_side};
    if (has_stq_layers()) {   // the STQ prompt path's per-card scratch: the FP16 dequant ring, the gate/up intermediate,
        // the fused path and the staging (session's build_scratch), plus the EXL3 MXFP8 prompt batch: weight blocks,
        // guard rows ([kStqMxRows][2F] fp32), 3 activation planes, small tables
        const uint64_t mx_exp = (uint64_t) kernels::exl3_mxfp8_expert_bytes(g.n_latent, g.n_ff_exp);
        const uint64_t mx_act = (uint64_t) prefill::mxfp8::act_bytes(kernels::kStqMxRows, g.n_latent);
        const uint64_t stq_room = (all_stq_pair1()
                                       ? (uint64_t) basalt::prefill::stq::scratch_bytes(1024, 32, g.n_latent, g.n_ff_exp) +
                                             (32ull << 20)
                                       : ctxp::stq_split_room_bytes(g.n_latent, g.n_ff_exp)) +
                                  (uint64_t) kernels::kStqMxBatch * mx_exp +
                                  (uint64_t) kernels::kStqMxRows * 8ull * (uint64_t) g.n_ff_exp + 3ull * mx_act +
                                  (4ull << 20);
        for (uint64_t& f : s.fixed) f += stq_room;
    }
    split_room_.clear();
    uint64_t room_total = 0;
    for (const model::GpuCards::Card& card : c.cards) {
        OnDevice here(card.device);
        size_t free_b = 0, total_b = 0;
        const uint64_t r = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0;
        split_room_.push_back(r);
        room_total += r;
    }
    s.room = split_room_;
    split_spec_ = s;   // mandatory non-expert bytes: split_place validates moved cuts against these, not optional experts
    // Weight each routed-expert layer by its share of both cards' leftover expert VRAM for automatic cuts, scaled by
    // each layer's undamped routing-miss weight (the inverse of kLayerSlotWeights's half-damped table) so early layers
    // with wider routing receive proportionally more expert VRAM per layer across any GPU VRAM pairing.
    uint64_t base_total = s.fixed[0] + s.fixed[1];
    double wsum = 0.0;
    const bool use_weights = (g.n_layers - g.n_dense) == 41 && g.n_expert == 512;
    auto moe_weight = [&](int l) -> double {
        if (l < g.n_dense || (size_t) l >= pack_.experts.size() || !pack_.experts[(size_t) l].present) return 0.0;
        const double base_w =
            use_weights ? std::max(0.1, 2.0 * (double) kLayerSlotWeights[(size_t) (l - g.n_dense)] - 1.0) : 1.0;
        // Weight by real per-expert bytes so mixed-quant packs (e.g. Q6_K + NVFP4) balance VRAM bytes across cards;
        // for homogeneous packs blob_bytes is constant and cancels out identically in wl / wsum. A v8 layer's mean
        // expert (its exact blobs summed over the experts) takes the place of the uniform blob.
        const ExpertLayer& el = pack_.experts[(size_t) l];
        const double exp_bytes =
            el.has_per_expert() ? (double) (el.total_bytes(g.n_expert) / (uint64_t) el.expert_bytes.size()) : (double) el.blob_bytes;
        return base_w * exp_bytes;
    };
    for (int l = 0; l < g.n_layers; ++l) {
        base_total += s.layer[(size_t) l];
        wsum += moe_weight(l);
    }
    if (c.diag_cut <= 0 && c.cards.size() == 2 && c.cards[0].device != c.cards[1].device && wsum > 0.0 && room_total > base_total) {
        const double expert_budget = (double) ((room_total - base_total) * 3 / 4);
        for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
            const double wl = moe_weight(l);
            if (wl <= 0.0) continue;
            const uint64_t full_e = pack_.experts[(size_t) l].total_bytes(g.n_expert);
            const uint64_t want_e = (uint64_t) (expert_budget * (wl / wsum));
            if (full_e > 0) s.layer[(size_t) l] += std::min(want_e, full_e);
        }
    }
    return s;
}

