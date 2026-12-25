// src/models/deepseek41/foresee.hpp - lab: LAB_FORESEE=file: a learned map (research-moe/topic/fit5.py) from what the experts of an early layer read to "expert e of a later layer carries a fifth of the
// token or more". It is asked once a window, on the card that runs the early layer; what it names and nobody holds is read from the drive while the layers in between run.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class Foresee {
public:
    static constexpr int kMost = 2048;   ///< names a window
    struct Name {
        int32_t id;      ///< layer * n_expert + expert
        float score;
    };
    struct Lesson {
        int32_t expert;   ///< counted from the map's first one
        uint32_t rows;    ///< the rows that leaned on it
    };

    /// A map that is asked before a step begins, while the drafter runs (research-moe/topic/fit7.py): it reads the next token's row of the token table and what some layers read for the token before.
    static bool before_step(const std::string& path);
    /// ... what it reads: 0, 1, 2: the row of the next token, of the one before it, ...; 1000 + K: what layer K's experts read for the last token.
    const std::vector<int32_t>& reads() const { return reads_; }
    float* input(int i) { return in_ + (size_t) i * (n_embd_ / (int) reads_.size()); }   ///< page-locked, to be filled before ask_before()
    void ask_before(void* stream);

    static const char* paths();   ///< LAB_FORESEE: one file, or several with a colon between them; null: off
    /// The layer whose experts' input the map in this file reads, or -1.
    static int layer_of(const std::string& path);
    /// Reads the file and puts the map on the current card.
    bool open(const std::string& path, int n_embd, int n_expert, int n_layers, std::string& err);
    ~Foresee();

    int layer() const { return k_; }
    uint64_t bytes() const { return ((uint64_t) rank_ * (uint64_t) (n_embd_ + n_)) * 2; }
    /// Starts the map on the rows x [n_tokens][n_embd] (on the card) behind what `stream` holds.
    void ask(const float* x, int n_tokens, void* stream);
    /// The names of the last ask once they have landed, best first: how many, or -1 while they have not; each answer is given once.
    int take(const Name*& names);
    void forget() { asked_ = false; }
    /// The first `kept` rows of the last ask are part of the text now; `truth`: what they really leaned on (row << 20 | id, any layer). The map's last matrix moves a little towards it, for the experts it had
    /// named and those it had missed (LAB_SEE_LEARN: the step, as a part of what would set the row right at once).
    void learn(int kept, const std::vector<const std::vector<int32_t>*>& truth, float rate, void* stream);
    long lessons() const { return lessons_; }
    /// What the map has learned since: its last matrix as fp16 behind a short head, into `path` (LAB_SEE_SAVE names the folder; a file of numbers of experts, no text). `restore`: true when the file fits this map and was taken over.
    bool save(const std::string& path) const;
    bool restore(const std::string& path);

private:
    int k_ = -1, rank_ = 0, n_embd_ = 0, n_ = 0, from_ = 0;   ///< n_: the experts it names, all of the layers from `from_ / n_expert` on
    std::vector<int32_t> reads_;
    float *in_ = nullptr, *in_dev_ = nullptr;
    uint16_t *a_ = nullptr, *b_ = nullptr;   ///< fp16 [rank][n_embd], [rank][n]
    float *bias_ = nullptr, *shift_ = nullptr, *z_ = nullptr;   ///< [n], [rank] (null: a plain product), [rows][rank]
    int* count_ = nullptr;
    struct Out {
        volatile uint32_t seq;
        int n;
        Name name[kMost];
    };
    Out* out_ = nullptr;   ///< mapped host memory
    static constexpr int kLessons = 1024;
    Lesson* lesson_ = nullptr;   ///< mapped host memory, read by the card behind the last window's end
    std::vector<int16_t> place_;
    int named_ = 0;              ///< the names of the last answer; 0: there was none
    long lessons_ = 0;
    uint64_t made_of_ = 0;       ///< a sum over the map's file: what was learned belongs to that map alone
    uint32_t seq_ = 0;
    bool asked_ = false;
};

/// The maps of a running model, once for all its chats (they take turns), and which window asked them last.
class SeeShared {
public:
    static bool wanted() { return Foresee::paths() != nullptr; }
    /// Opens every file of LAB_FORESEE on the card (`device_of(layer)`) that runs its layer, and with LAB_SEE_SAVE=folder what each had learned before.
    bool open(const std::function<int(int)>& device_of, int n_embd, int n_expert, int n_layers, std::string& err);
    ~SeeShared();   ///< with LAB_SEE_SAVE: writes down what the maps have learned
    uint64_t bytes() const;

    std::vector<std::unique_ptr<Foresee>> maps;
    std::unique_ptr<Foresee> before;   ///< the one that is asked before the step, on the first card
    struct Rows {
        int layer;
        float* at;   ///< page-locked [kRows][n_embd]: what the layer's experts read in the last window
    };
    static constexpr int kRows = 8;
    std::vector<Rows> kept;
    const void* asked_by = nullptr;   ///< the session of the last window, that window's first position and its rows
    int64_t pos = -1;
    int rows = 0;
    std::mutex sent_mu;
    std::vector<Foresee::Name> sent;   ///< LAB_PIPE, LAB_PAIR: names of the first card's map for the second card's layers, whose store is the other thread's

private:
    std::vector<int> device_;
};

}  // namespace basalt::models::deepseek41
