// src/models/deepseek41/prefill_parts.inc - part of PrefillImpl (prefill.cpp), inside its class: a chunk that several conversations share (lab: LAB_GROUP_READ).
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
