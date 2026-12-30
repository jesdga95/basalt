// include/basalt/core/expert_tier_lab_own.inc - the lab switches' part of ExpertTier's own members (included inside the class, expert_tier.hpp; their order counts: later_reads_ ends before later_).
    using Later = LabLater; using Wish = LabWish; using Guest = LabGuest;   ///< lab: a read behind the decode or ahead of a layer, an expert left out, a guest place
    std::vector<std::unique_ptr<Later>> later_; std::unique_ptr<core::LabQueueReads> later_reads_;   // after later_: it ends first
    /// lab: LAB_POOL=1: the layers share the RAM places, so that a layer with more need holds more experts; the one that was used longest ago in any layer leaves. A place is then `span_` * the layer whose span holds it + its slot there (0: each layer has its own).
    int32_t span_ = 0; void pool_open();
    /// lab: LAB_LAND=1: a RAM place has 4 KB more, and an expert lies in it at the same distance from a 4 KB border as in the file: the drive writes it there itself, without the copy out of a buffer that every read needed (an expert is 1687.5 blocks of 4 KB)
    uint64_t slack_ = 0;
    uint64_t ram_stride(int layer) const { const uint64_t b = s_.layers[(size_t) layer].blob_bytes; return slack_ > 0 ? (b + slack_ - 1) / slack_ * slack_ + slack_ : b; }
    uint8_t* place_ptr(int layer, int32_t place, int e) const {
        if (has_place_off(layer)) return place_ptr(layer, place);
        const int home = span_ > 0 ? place / span_ : layer;
        return ram_[(size_t) home] + (size_t) (span_ > 0 ? place % span_ : place) * (size_t) ram_stride(home) + (slack_ > 0 ? (size_t) (blob_off_at(layer, e) % slack_) : 0);
    }
    /// A RAM place for an expert of `layer`: a vacant one or its victim's, never one of `busy` or the source of a copy on its way; -1: none.
    /// `busy_layer`: the layer `busy` are experts of (-1: `layer`).
    int32_t take_place(int layer, const int32_t* busy, int n_busy, bool keep_twice = false, int busy_layer = -1);
    /// lab: LAB_HOT=N: up to N experts the routing wanted and the lossy rule left out wait in a list; whenever a background read is free, the one used most of late (a count that halves every 128 tokens) is read next, whatever its layer.
    static int lab_hot(); std::vector<Wish> wishes_;
    std::vector<uint8_t> wished_;            ///< [layer * n_expert + e] in wishes_
    std::vector<float> hot_;                 ///< [layer * n_expert + e] uses, as of token hot_at_
    std::vector<uint64_t> hot_at_, sq_at_;   ///< the token at which hot_ and sq_ stand
    float hot_now(size_t id) const { return hot_[id] * std::exp2(-(float) (token_ - hot_at_[id]) / 128.0f); }
    void warm(size_t id, float by) { hot_[id] = hot_now(id) + by, hot_at_[id] = token_; }
    void learn_hot(int layer, const int32_t* wants, int n, const int32_t* ids, int k);
    /// lab: LAB_RULE. 1: which expert leaves RAM and which wish is read first go by the squares of the weights it was chosen with in the last 32, 128 and 512 tokens (by its place among the choices, whose squares are known on average). 2: by its uses. Either needs the counts that LAB_HOT keeps. Both: an expert moves to a card only when it was used LAB_RULE_UP times (4) as often of late as the one that has to leave there, the least used of the layer.
    std::vector<std::array<float, 3>> sq_;   ///< [layer * n_expert + e] the squares, as of token sq_at_
    static float old(int half, uint64_t tokens);   ///< what a count is worth after `tokens`: half: 0, 1, 2 for a half-life of 32, 128, 512
    float worth(size_t id) const; bool only_cold_ = false;    ///< lab: LAB_SWAP: take_place gives up nothing that this window has asked for
    float least_gain_ = 0.0f;   ///< lab: take_place gives up nothing worth this or more (0: whatever is worth the least)
    bool earns_card(int layer, int e) const;
public:
    static int lab_rule();
    /// A window's choices [n_tokens][k], the heaviest first, whether they were computed or not (-1: not known). `reach`: how likely each row counts.
    void note_choices(int layer, const int32_t* ids, int n_tokens, int k, const float* reach);
private:
    uint32_t care_rows_ = 0; float care_fast_ = -1.0f, care_slow_ = -1.0f, row_waits_[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    int64_t learned_ = 0, unlearned_ = 0, early_reads_ = 0, early_used_ = 0, early_met_ = 0, swapped_ = 0, not_kept_ = 0, not_worth_ = 0;   ///< lab: counts for the report
    Later* early_[kMaxK] = {}; int n_early_ = 0;   ///< [read of the last lookup] the early read it waits for (their entries are the last ones)
    std::vector<uint8_t> named_;             ///< [layer * n_expert + e] read early and not asked for yet
    struct { long n = 0, experts = 0; double ms = 0; } wait_[3];   ///< lab: waits for the drive: for an expert nobody had named, for one a learned map had named (late), for one a look ahead had named
    std::vector<float> wait_by_;   ///< lab: [layer * 2 + (0: nobody had named it, 1: somebody had)] ms
    std::vector<Guest> guests_; uint8_t* guest_mem_ = nullptr; cudaStream_t guest_stream_ = nullptr;
    uint64_t guest_stride_ = 0; size_t guest_next_ = 0; int64_t guests_in_ = 0, guests_met_ = 0, guests_late_ = 0; void guests_open(); void guests_close();
    void lab_close();                       ///< the destructor's part for all of the lab's
    /// The place that holds the expert, landed (with `keep` it stays until the token is through its layer); null: none.
    const uint8_t* guest_at(int layer, int expert, bool keep); std::vector<uint64_t> heat_at_;         ///< lab: [layer] the token its heat stands at (LAB_HEAT_ALL)
    std::vector<float> heat_;               ///< lab: [layer * n_expert + e]
    int64_t heated_ = 0, heated_card_ = 0; bool open_later(std::string& err); void later_land(bool wait); bool lands_late() const;   ///< lab: LAB_LAZY
    void land_arrived(int layer); std::vector<uint8_t> arrived_;   ///< lab: ... the copies that are there take their places
    bool on_its_way(int layer, int e) const;   ///< lab: a copy of the expert to the card is queued or running
