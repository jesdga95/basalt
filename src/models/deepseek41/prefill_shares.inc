// src/models/deepseek41/prefill_shares.inc - part of PrefillImpl (prefill.cpp), inside its class: a chunk that several conversations share (lab), and the second
// card's prompt share in --gpu-mode split.
    bool run_parts(std::vector<PrefillPart>& parts, std::string& err, const model::PrefillCallbacks& callbacks) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        std::vector<int> at(parts.size(), 0);
        const int yl = skip_layer();
        const auto far = [&](size_t i) -> int {   // how many of a part's next rows need no layer past yl
            const PrefillPart& p = parts[i];
            const int64_t cut = yl > 0 ? prefillp::far_below(p.pos0 + p.n, g_.n_layers, yl, kWindow) : 0;
            return (int) std::clamp<int64_t>(cut - (p.pos0 + at[i]), 0, p.n - at[i]);
        };
        std::vector<size_t> order(parts.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return far(a) > far(b); });
        for (PrefillPart& p : parts) {
            p.left = false;
            if (p.pos0 == 0) {
                p.hist->clear();
                for (int c = 0; c < nc_; ++c) p.ops[c]->reset();
            }
            if ((int64_t) p.hist->size() != p.pos0) {
                err = "positions must be consecutive from 0 (the session keeps one sequence)";
                return false;
            }
        }
        struct Leave {   // a chunk of one conversation is what everything else runs
            std::vector<Seg>& s;
            ~Leave() { s.clear(); }
        } leave{segs_};
        struct Uncut {
            int64_t& c;
            ~Uncut() { c = 0; }
        } uncut{cut_};
        int read = 0;
        for (;;) {   // each chunk takes the parts in their order, as many rows as it holds; the last one may go on in the next
            segs_.clear();
            std::vector<int32_t> tokens, none;
            cut_ = 0;
            for (size_t i : order) {
                const int n = std::min(parts[i].n - at[i], cap_ - (int) tokens.size());
                if (n <= 0) continue;
                if (segs_.empty()) {
                    cut_ = std::min(far(i), n);
                    parts[i].left = parts[i].left || cut_ > 0;
                }
                segs_.push_back({&parts[i], (int) i, at[i], n, (int) tokens.size()});
                tokens.insert(tokens.end(), parts[i].tokens + at[i], parts[i].tokens + at[i] + n);
            }
            if (segs_.empty()) return true;
            err_.clear();
            const bool ok = chunk(tokens.data(), nullptr, (int) tokens.size(), 0, 0, none, nullptr, 0, nullptr);
            if (!ok) sync_streams();
            if (!ok) {
                err = err_.empty() ? "deepseek41: prefill failed" : err_;
                return false;
            }
            for (const Seg& s : segs_) at[(size_t) s.part] += s.n;
            read += (int) tokens.size();
            if (callbacks.progress) callbacks.progress(read);
        }
    }

    void open_split_shares(int total_tokens, bool allow_skip = true) override {
        if (nc_ < 2 || dev_[0] == dev_[1] || total_tokens < kMinSplitShareTokens) return;
        // lab: LAB_SHARE=0: the cards do not help each other in a prompt. They did where some 200 MiB happened to be free; the processor's part (LAB_CPU_MANY) does as much for the slow link, and asking the driver for the cards' rates took 25 ms a prompt
        static const bool lab_off = [] { const char* v = std::getenv("LAB_SHARE"); return v != nullptr && v[0] == '0'; }();
        if (lab_off) return;
        if (split_share_[0] || split_share_[1] || split_stq_[0] || split_stq_[1]) {
            if (!split_share_skip_ || allow_skip) return;
            close_split_shares();
        }
        const size_t slot = m_.prompt_host().slot;
        if (slot == 0) return;
        bool all_exl3 = !m_.pack().experts.empty();
        bool any_exl3 = false;
        uint64_t max_stq_blob[2] = {0, 0};
        for (size_t il = 0; il < m_.pack().experts.size(); ++il) {
            const ExpertLayer& e = m_.pack().experts[il];
            bool exl3 = kernels::cpu::exl3_supported(e.gu_type) || kernels::cpu::stq_pair_supported(e.gu_type);
            if (!exl3)
                for (int t : e.expert_gu_type)
                    if (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t)) { exl3 = true; break; }
            if (exl3) {
                any_exl3 = true;
                const int c = m_.card_of((int) il);
                for (int i = 0; i < g_.n_expert; ++i)
                    max_stq_blob[(size_t) c] = std::max<uint64_t>(max_stq_blob[(size_t) c], e.blob_size(i));
            } else {
                all_exl3 = false;
            }
        }
        const double macs = 3.0 * (double) g_.n_embd * (double) g_.n_ff_exp;
        const core::DeviceRates r[2] = {core::device_rates(dev_[0]), core::device_rates(dev_[1])};
        prefill::ShareRates rates[2]{};
        for (int c = 0; c < 2; ++c) {
            const core::DeviceRates &rm = r[c], &rp = r[1 - c];
            rates[c].link0 = rm.link_bytes;
            rates[c].link1 = rp.link_bytes;
            rates[c].rows0 = rm.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].rows1 = rp.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].sm_hz0 = rm.sm_hz;
        }
        uint64_t floor_c[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr) floor_c[c] = t->free_floor();
        }
        if (any_exl3) {
            const int max_t = std::min(cap_, total_tokens);
            for (int c = 0; c < 2; ++c) {
                if (max_stq_blob[c] == 0) continue;
                std::string te;
                if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer()) continue;
                const int p = 1 - c;
                StqPeerPrefill::Dims d;
                d.main_device = dev_[c];
                d.peer_device = dev_[p];
                d.n_embd = g_.n_embd;
                d.n_ff = g_.n_ff_exp;
                d.max_tokens = max_t;
                d.max_rows = (int64_t) max_t * g_.n_used;
                d.max_blob_bytes = (size_t) max_stq_blob[c];
                d.peer_reserve_bytes = std::max(kSplitShareHeadroom, floor_c[p]);
                d.enable_reduce = true;
                d.allow_fp16_x = true;
                auto sp = std::make_unique<StqPeerPrefill>();
                std::string ignore;
                if (!sp->open(d, ignore)) continue;
                split_stq_[c] = std::move(sp);
                if (cd_[c].ffn) cd_[c].ffn->set_split_stq(split_stq_[c].get(), rates[c]);
            }
            if (split_stq_[0] || split_stq_[1])
                basalt::log::info("basalt deepseek41",
                                  "split prompt StqPeerPrefill: card 0->1 %s%s, card 1->0 %s%s (up to %d tokens)",
                                  split_stq_[0] ? "active" : "off",
                                  (split_stq_[0] && split_stq_[0]->has_reduce()) ? "+reduce" : "",
                                  split_stq_[1] ? "active" : "off",
                                  (split_stq_[1] && split_stq_[1]->has_reduce()) ? "+reduce" : "", max_t);
        }
        if (all_exl3) return;
        const int max_t = std::min(cap_, total_tokens);
        const int yl = allow_skip ? skip_layer() : -1;
        const int64_t past_yl = yl > 0 ? (int64_t) (g_.n_layers - yl) * (kWindow - 1) + kWindow : (int64_t) cap_;
        int max_t_c[2] = {max_t, max_t};
        uint64_t ahead_need[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            if (yl > 0 && m_.tier_lo(c) >= yl)
                max_t_c[c] = std::min<int>(max_t, (int) std::min<int64_t>(cap_, past_yl));
            if ((int64_t) max_t_c[c] * (int64_t) g_.n_used >= prefillp::kAheadPairs)
                ahead_need[c] = prefillp::ahead_bytes(m_.prompt_dims());
        }
        const auto make_dims = [&](int lexp, int lrows, int bufs, int stage_bufs) {
            prefill::PeerShare::Dims d;
            d.n_embd = g_.n_embd;
            d.n_ff = g_.n_ff_exp;
            d.launch_experts = lexp;
            d.launch_rows = lrows;
            d.stage_bufs = stage_bufs;
            d.bufs = bufs;
            d.group_bytes = slot * (size_t) d.launch_experts;
            d.act_bytes = basalt::prefill::mmq::q8_bytes(cap_, g_.n_embd);
            d.max_tokens = cap_;
            d.max_rows = (int64_t) cap_ * g_.n_used;
            d.n_expert = g_.n_expert;
            d.scratch_now = true;
            return d;
        };
        const auto try_open = [&](int c, int lexp, int lrows, int bufs) -> bool {
            const int p = 1 - c;
            const uint64_t base_peer_keep = ahead_need[p] + std::max(kSplitShareHeadroom, floor_c[p]);
            const uint64_t need_main = basalt::prefill::mmq::q8_bytes(2048, g_.n_embd) + ahead_need[c] +
                                       std::max(kSplitShareHeadroom, floor_c[c]);
            uint64_t free_p = 0, free_m = 0, tot = 0;
            std::string why;
            if (!core::device_memory(dev_[p], free_p, tot, why) || !core::device_memory(dev_[c], free_m, tot, why) ||
                free_m < need_main)
                return false;
            const int min_sb = std::min(bufs, 2);
            const prefill::PeerShare::Dims d0 = make_dims(lexp, lrows, bufs, 0), d1 = make_dims(lexp, lrows, bufs, 1);
            const uint64_t per_sb = prefill::PeerShare::peer_bytes(d1) - prefill::PeerShare::peer_bytes(d0);
            const uint64_t acc_keep = (uint64_t) max_t_c[c] * (uint64_t) g_.n_embd * 4 + (32ull << 20);
            const uint64_t fixed_p = prefill::PeerShare::peer_bytes(d0) + base_peer_keep;
            int sb = min_sb;
            if (per_sb > 0 && free_p > fixed_p + acc_keep + (uint64_t) min_sb * per_sb) {
                const DevTensor* qb = m_.tensor(m_.tier_lo(c), "attn_q_b.weight");
                const double pre_cyc = (qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8 : prefillp::kPreRouteCycles;
                const double lead_s = rates[c].sm_hz0 > 0 ? (double) max_t_c[c] * pre_cyc / rates[c].sm_hz0 : 0.0;
                const int lead_g = (d1.group_bytes > 0 && rates[c].link1 > 0)
                                       ? (int) std::ceil(lead_s * rates[c].link1 / (double) d1.group_bytes) + 2 : min_sb;
                const int max_sb = std::max(min_sb, std::min(prefill::PeerShare::kMaxStageBufs, (g_.n_expert + lexp - 1) / lexp));
                const int room_g = (int) std::min<uint64_t>((free_p - fixed_p - acc_keep) / per_sb, (uint64_t) max_sb);
                sb = std::clamp(std::min(lead_g, room_g), min_sb, max_sb);
            }
            const prefill::PeerShare::Dims d = make_dims(lexp, lrows, bufs, sb);
            if (free_p < prefill::PeerShare::peer_bytes(d) + base_peer_keep) return false;
            auto sh = std::make_unique<prefill::PeerShare>();
            std::string ignore;
            if (!sh->open(dev_[c], dev_[p], d, ignore)) return false;
            split_share_[c] = std::move(sh);
            if (cd_[c].ffn) cd_[c].ffn->set_split_share(split_share_[c].get(), rates[c]);
            return true;
        };
        // lab: LAB_HELPER=1: the helper that counts stands on the card with the faster link and computes RAM experts for the card whose own link is slow (6.4 against 27 GB/s here: in a prompt of
        // 2,400 tokens that card copied for 1.9 of 3.1 s). Without this it opened only where some 300 MiB happened to be free. Its tier gives it the room; the helper the other way round is left out
        static const bool lab_helper = [] { const char* v = std::getenv("LAB_HELPER"); return v != nullptr && v[0] == '1'; }();
        for (int k = 0; k < (lab_helper ? 1 : 2); ++k) {
            const int c = lab_helper ? (rates[0].link0 < rates[1].link0 ? 0 : 1) : k;
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer_share()) continue;
            if (lab_helper) {
                const int p = 1 - c;
                core::OnDevice there(dev_[p]);
                const uint64_t need = prefill::PeerShare::peer_bytes(make_dims(6, 2048, 3, 3)) + ahead_need[p] + kSplitShareHeadroom + (uint64_t) max_t_c[c] * (uint64_t) g_.n_embd * 4 + (32ull << 20);
                if (core::ExpertTier* t = op_[p] ? op_[p]->expert_tier(te) : nullptr) (void) t->lend(need);
            }
            if (!try_open(c, 6, 2048, 3)) (void) try_open(c, 6, 1024, 2);
        }
        split_share_skip_ = allow_skip;
        if (split_share_[0] || split_share_[1])
            basalt::log::info("basalt deepseek41", "split prompt PeerShare: card 0->1 %s, card 1->0 %s (up to %d tokens)",
                              split_share_[0] ? "active" : "off", split_share_[1] ? "active" : "off", cap_);
    }

    void close_split_shares() override {
        if (!split_share_[0] && !split_share_[1] && !split_stq_[0] && !split_stq_[1]) return;
        sync_streams();
        for (int c = 0; c < nc_; ++c) {
            if (cd_[c].ffn) {
                cd_[c].ffn->set_split_share(nullptr, {});
                cd_[c].ffn->set_split_stq(nullptr, {});
            }
        }
        split_share_[0].reset();
        split_share_[1].reset();
        split_stq_[0].reset();
        split_stq_[1].reset();
        split_share_skip_ = false;
    }
