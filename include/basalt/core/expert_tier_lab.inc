// include/basalt/core/expert_tier_lab.inc - the lab switches' part of ExpertTier's public members (included inside the class, expert_tier.hpp).
    /// lab: LAB_LEARN=N: the experts the routing wanted and a lossy flag left out are read behind the decode, up to N at once, so that the next word finds them in RAM. Called after the layer's own reads; `wants` [n]: experts of `layer` or -1, the weightiest first; `ids` [k]: the experts of the layer's lookup, whose places stay. LAB_LEARN_BESIDE=N: the same beside the look ahead, N more at once, behind every read a layer waits for or will soon
    static int learn_beside();
    /// lab: LAB_LOOK: from which part of its token's weight on a missing expert is waited for (as LAB_WAIT), from now on: `slow` for the window's rows whose bit is set in `rows`, `fast` for the others.
    void set_care(uint32_t rows, float fast, float slow) { care_rows_ = rows, care_fast_ = fast, care_slow_ = slow; }
    /// LAB_ROW_WAIT=1: the limit of each of the window's first 8 rows, times this (null: 1)
    void set_row_waits(const float* f) { for (int i = 0; i < 8; ++i) row_waits_[i] = f != nullptr ? f[i] : 1.0f; }
    static bool by_row(); static bool see_learns();   ///< lab: LAB_SEE_LEARN=rate: the learned maps (LAB_FORESEE) go on learning from what each window's tokens really chose
    bool careful() const { return care_fast_ >= 0.0f && care_rows_ != 0; }   ///< does a row of this window wait longer?
    static int plan_care();   ///< lab: LAB_PLAN_CARE
    uint32_t in_time() const { return plan_care() == 2 && careful() ? care_rows_ : 0u; }   ///< lab: rows of a planned window none of whose experts comes a layer late
    bool learning() const { return !later_.empty() && (!looks_ahead() || learn_beside() > 0); }
    /// lab: LAB_EARLY=D: a layer's router input is also shown to the router of the layer D further on; the experts it names there and that only the file holds are read in the drive's idle time. `early` starts one such read into a RAM place, never one of `busy` (experts of `layer`); it counts as used now, or the next such read would take its place before the layer comes. False when it is at hand or on its way, or nothing is free.
    static int lab_early();
    /// lab: LAB_GHOST=1: while a layer waits for the file, the cards go on without the missing experts, only to learn what the next layers will ask for (`peek`: where the experts are, nothing stamped or read); those are read by `early`.
    static bool lab_ghost(); static bool looks_ahead() { return lab_early() > 0 || lab_ghost(); }
    void peek(int layer, const int32_t* ids, int k, Lookup& lk);
    /// Whether every read of the last lookup has landed; reads ahead go on from then.
    bool reads_landed() const;
    bool early(int layer, int expert, const int32_t* busy = nullptr, int n_busy = 0, int patient = 0);
    /// lab: LAB_FORESEE: the same for a layer further on (`patient` 1; 2: for the layers that run first): the read makes way for every read a layer waits for.
    bool at_hand_or_coming(int layer, int e) const; void note_wait(double ms);    ///< lab: a layer has waited so long for what the last read_misses asked for
    int guests_moving() const;    ///< lab: LAB_SEE_GUESTS: copies to guest places on their way
    int64_t guests_in() const { return guests_in_; }
    bool in_ram_only(int layer, int e) const { return res_[(size_t) layer * n_expert_ + e] < 0 && pinned(layer, e); }
    void land_reads() { later_land(false); }   ///< what was read ahead and has landed counts from now on
    /// ... and one that is at hand and will likely be asked for in this window: nothing takes its place before that. `ahead`: this store's part of the window has not begun (begin_token), its lookups are still to come.
    void keep_for_now(int layer, int e, bool ahead, int windows = 1) { uint64_t& s = stamp_[(size_t) layer * n_expert_ + e]; s = std::max(s, tick_ + (ahead ? (uint64_t) (n_layers_ * windows) : 0)); }
    /// lab: LAB_GUESTS=N: N places of the card beside its slots, for experts that RAM holds and a look ahead has named: they are copied there while a layer waits for the file, and the card computes them instead of the processor when their layer comes. An expert is the same bytes wherever it stands, so nothing else changes.
    static int lab_guests(); void invite(int layer, int expert); void invite_landed();   ///< the experts read ahead that have landed in RAM meanwhile
    /// lab: the experts a look ahead found at hand stay until the layer comes.
    void touch(int layer, const int32_t* ids, int k);
    /// lab: LAB_WARM=N (with LAB_EARLY=1 and LAB_CPU_GROUPS=1): up to N experts of the next layer that only RAM holds and that its router names one layer early are read into the processor's cache between two batches. `warm` puts one on the list, `warm_start` begins once the layer's own batch is done; the next batch ends it. A wrong guess costs nothing but the read.
    static int lab_warm() { static const int n = [] { const char* v = std::getenv("LAB_WARM"); return v != nullptr ? std::atoi(v) : 0; }(); return n; }
    bool warm(int layer, int expert, int list = 0); bool cpu_batch_active() const { return cpu_batch_active_; }   ///< a batch of this store is at work: started, not finished
    void warm_start(int list = 0) { if (lab_warm() > 0 && pool_ && pool_->groups() > 1) pool_->warm_start(list); }   ///< `list`: the card's: the halves of a token on both cards each have their own (LAB_PAIR)
    bool at_hand(int layer, int expert) const { return res_[(size_t) layer * n_expert_ + expert] >= 0 || pinned(layer, expert); }
    void learn(int layer, const int32_t* wants, int n, const int32_t* ids, int k);
    /// lab: LAB_PROMPT_HEAT=H: a prompt's own choices of experts count (half forgotten after H of its tokens), and the RAM tier takes the experts that have the most of it while the prompt reads them from the file anyway, so that the reply finds them. 0: off.
    static double prompt_heat(); int64_t lab_at_hand(int* hottest = nullptr) const;   ///< lab: how many different experts the card and RAM hold; `hottest`: how many % of them the prompts' heat would choose
    void heat_add(int layer, const int32_t* ids, int n_tokens, int k, const uint8_t* marks = nullptr);   ///< `marks` [token]: a chat's mark
    static bool heat_all(); void heat_age(int layer); float heat_of(int layer, int e) const { return heat_.empty() ? 0.0f : heat_[(size_t) layer * n_expert_ + e]; }
    /// The exchange that is worth it: `in` are file experts, `out` as many RAM experts with less heat that make room (one a card holds as well first), the hottest and the coldest first.
    void heat_plan(int layer, std::vector<int32_t>& in, std::vector<int32_t>& out) const;
    uint8_t* heat_take(int layer, int in, int out);   ///< `in` takes the place of `out`: the caller fills the returned bytes before anything reads them.
    /// The same for the card's slots: `in` are experts that are not on the card, in RAM or not; heat_take_card gives the slot's device address.
    void heat_plan_card(int layer, std::vector<int32_t>& in, std::vector<int32_t>& out) const; uint8_t* heat_take_card(int layer, int in, int out);
    /// lab (LAB_COLDEST): the expert that leaves memory for a new one: the coldest of card and RAM together, among those `free` allows. One that both hold leaves RAM first (twice).
    struct Coldest { int expert = -1; bool on_card = false, twice = false; float heat = 0.0f; }; Coldest heat_coldest(int layer, const std::vector<uint8_t>& free, bool card_only) const;
    bool heat_swap(int layer, int in, int out, uint8_t*& slot, uint8_t*& place);   ///< lab: `in` (in RAM) and `out` (on the card) change places: out's bytes go from `slot` to `place`, then in's into `slot`. False: not possible.
    void heat_stamp(int layer);   ///< The held experts' recency follows the heat, so the coldest leave first when the reply starts.
