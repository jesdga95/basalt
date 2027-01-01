#pragma once
// Teacher-forced quality gate against a llama.cpp KL-divergence base (`llama-perplexity --kl-divergence-base`).
// The base file holds "_logits_", n_ctx (u32), n_vocab, n_chunk (i32), the n_chunk * n_ctx evaluation tokens, then
// per chunk the n_ctx - 1 - n_ctx/2 scored rows (positions n_ctx/2 .. n_ctx-2), each row two floats (scale, min
// log-prob) and n_vocab log-probs quantized to uint16 over [min, max], padded to an even count.
// A serve request with `ppl=K` reads chunk K's first half as its prompt and then teacher-forces the rest through
// the verify windows; every scored row is compared with the base row here and written as one line to
// --ppl-out: chunk pos target nll nll_base kld same_top top top_base dlogp_top_base.
// A request with `score=N` (no base) is its own token stream: ids[0..N] are the prompt, the rest are teacher-forced
// the same way, and each row from N on (predicting the token after it) goes to --ppl-out: with `score_top=K` (K >= 1)
// one text line, pos target lp_target lse then K id:lp pairs (the likeliest first, ties to the lower id); with K = 0
// the whole row binary, the position (int64), the target (int32) and n_vocab float32 log probabilities.
// The base file and the output file are shared by every gate request in the process; the scored stream of one
// request (its tokens, chunk, async row) is a Session, so concurrent gate requests never share that state.
// A batch slot carries its request's Session the same way: the slot's windows feed the gate's tokens forced
// and score each fed row, so --parallel gate runs judge lossy settings under real concurrency. ppl_force=1
// (drafted windows judged against the chunk) stays solo-only.
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::program {

class PplGate {
public:
    /// the base file and the output file, set from --ppl-base and --ppl-out before the first get()
    static void configure(const std::string& base, const std::string& out);
    static PplGate& get();
    bool available() const { return fd_ >= 0 && out_ != nullptr; }
    int64_t n_ctx() const { return n_ctx_; }
    int64_t n_vocab() const { return n_vocab_; }
    int64_t n_chunk() const { return n_chunk_; }

    // one request's gate stream over the shared base and output
    struct Session {
        explicit Session(PplGate& g) : g_(g) {}
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;

        int64_t first() const { return stream_ ? s_first_ : g_.n_ctx_ / 2; }
        int64_t end() const { return stream_ ? (int64_t) tok_.size() - 1 : g_.n_ctx_ - 1; }   // one past the last scored position
        int32_t token(int64_t pos) const { return tok_[(size_t) pos]; }

        // the chunk's tokens; the request's prompt must be the chunk's first n_ctx/2 + 1 tokens
        bool begin(int chunk, const int64_t* ids, int64_t n, int64_t n_vocab, std::string& err);

        // the request's own stream: ids[0..n), rows first .. n-2 scored, `top` likeliest per row (0: the whole row)
        bool begin_stream(const int64_t* ids, int64_t n, int64_t first, int top, int64_t n_vocab, std::string& err);

        // score row `pos` from its head logits (copied); the work runs beside the next window
        bool score(int64_t pos, std::vector<float>&& logits, std::string& err);
        bool wait(std::string& err);
        // the chunk is done: flush its lines and let the page cache drop the base rows it read
        bool finish(std::string& err);

    private:
        // a stream row: its log probabilities, as score=N says
        bool stream_row(int64_t pos, const std::vector<float>& lg);

        // the same arithmetic as llama-perplexity's KL-divergence pass
        bool row(int64_t pos, const std::vector<float>& lg);

        PplGate& g_;
        int chunk_ = -1;
        bool stream_ = false;   // score=N: the request's own stream, no base
        int64_t s_first_ = 0;
        int64_t vocab_ = 0;     // score=N: the request's vocabulary, from begin_stream
        int s_top_ = 0;
        std::vector<int32_t> tok_;
        std::vector<uint16_t> base_;
        std::future<bool> pending_;
    };

private:
    static std::pair<std::string, std::string>& paths();
    PplGate();
    ~PplGate();
    void close_fd();
    bool read_at(void* dst, size_t bytes, uint64_t off) const;

    friend struct Session;
    int fd_ = -1;
    std::FILE* out_ = nullptr;
    std::mutex out_mu_;   // one row at a time into the shared output, from any session
    int64_t n_ctx_ = 0, n_vocab_ = 0, n_chunk_ = 0, row_u16_ = 0;
};

}  // namespace basalt::program
