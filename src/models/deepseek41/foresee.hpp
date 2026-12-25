// src/models/deepseek41/foresee.hpp - lab: LAB_FORESEE=file: a learned map (research-moe/topic/fitmap.py) from what the experts of an early layer read to "expert e of a later layer carries a fifth of the
// token or more". It is asked once a window, on the card that runs the early layer; what it names and nobody holds is read from the drive while the layers in between run.
#pragma once

#include <cstdint>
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

    static const char* paths();   ///< LAB_FORESEE: one file, or several with a colon between them; null: off
    /// The layer whose experts' input the map in this file reads, or -1.
    static int layer_of(const std::string& path);
    /// Reads the file and puts the map on the current card.
    bool open(const std::string& path, int n_embd, int n_expert, int n_layers, std::string& err);
    ~Foresee();

    int layer() const { return k_; }
    /// What a map may read beside the rows themselves: what layer `layer` read for the last token before this window, or the running mean of its rows before it (half of it forgotten after half() tokens).
    struct More {
        int layer;
        bool mean;
    };
    const std::vector<More>& more() const { return more_; }
    float half() const { return half_; }
    /// The place for more()[i], n_embd numbers in page-locked memory; to be filled before ask().
    float* more_at(int i) { return u_ + (size_t) i * n_embd_; }
    /// Starts the map on the rows x [n_tokens][n_embd] (on the card) behind what `stream` holds.
    void ask(const float* x, int n_tokens, void* stream);
    /// The names of the last ask once they have landed, best first: how many, or -1 while they have not; each answer is given once.
    int take(const Name*& names);
    void forget() { asked_ = false; }

private:
    int k_ = -1, rank_ = 0, n_embd_ = 0, n_ = 0, from_ = 0;   ///< n_: the experts it names, all of the layers from `from_ / n_expert` on
    std::vector<More> more_;
    float half_ = 0;
    float *u_ = nullptr, *ud_ = nullptr;   ///< [more][n_embd], and its copy on the card
    uint16_t *a_ = nullptr, *b_ = nullptr;   ///< fp16 [rank][(1 + more) * n_embd], [rank][n]
    float *bias_ = nullptr, *shift_ = nullptr, *z_ = nullptr;   ///< [n], [rank] (null: a plain product), [rows][rank]
    int* count_ = nullptr;
    struct Out {
        volatile uint32_t seq;
        int n;
        Name name[kMost];
    };
    Out* out_ = nullptr;   ///< mapped host memory
    uint32_t seq_ = 0;
    bool asked_ = false;
};

}  // namespace basalt::models::deepseek41
