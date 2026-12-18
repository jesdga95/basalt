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
    static void configure(const std::string& base, const std::string& out) {
        paths().first = base;
        paths().second = out;
    }
    static PplGate& get() {
        static PplGate g;
        return g;
    }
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
        bool begin(int chunk, const int64_t* ids, int64_t n, int64_t n_vocab, std::string& err) {
            // Drain any abandoned async scoring task before touching stream_, tok_, or chunk_.
            if (pending_.valid()) (void) pending_.get();
            stream_ = false;
            if (!g_.available()) { err = "ppl: --ppl-base / --ppl-out not set or not readable"; return false; }
            if (n_vocab != g_.n_vocab_) { err = "ppl: the base has another vocabulary size"; return false; }
            if (chunk < 0 || chunk >= g_.n_chunk_) { err = "ppl: chunk out of range"; return false; }
            if (n != first() + 1) { err = "ppl: the prompt must be the chunk's first n_ctx/2 + 1 tokens"; return false; }
            tok_.resize((size_t) g_.n_ctx_);
            if (!g_.read_at(tok_.data(), tok_.size() * 4, 20 + (uint64_t) chunk * (uint64_t) g_.n_ctx_ * 4)) {
                err = "ppl: reading the chunk tokens failed";
                return false;
            }
            for (int32_t t : tok_)
                if (t < 0 || t >= g_.n_vocab_) { err = "ppl: a chunk token is outside the vocabulary"; return false; }
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] != tok_[(size_t) i]) { err = "ppl: the prompt differs from the chunk tokens"; return false; }
            chunk_ = chunk;
            return true;
        }

        // the request's own stream: ids[0..n), rows first .. n-2 scored, `top` likeliest per row (0: the whole row)
        bool begin_stream(const int64_t* ids, int64_t n, int64_t first, int top, int64_t n_vocab, std::string& err) {
            // Drain any abandoned async scoring task before touching stream_ or tok_.
            if (pending_.valid()) (void) pending_.get();
            if (g_.out_ == nullptr) { err = "score: --ppl-out not set or not writable"; return false; }
            if (first < 0 || first >= n - 1) { err = "score: the scored position is not inside the stream"; return false; }
            if (top < 0 || top > 256) { err = "score: score_top is 0 (the whole row) to 256"; return false; }
            tok_.assign(ids, ids + n);
            for (int32_t t : tok_)
                if (t < 0 || t >= n_vocab) { err = "score: a token outside the vocabulary"; return false; }
            stream_ = true;
            s_first_ = first;
            s_top_ = top;
            vocab_ = n_vocab;
            return true;
        }

        // score row `pos` from its head logits (copied); the work runs beside the next window
        bool score(int64_t pos, std::vector<float>&& logits, std::string& err) {
            if (!wait(err)) return false;
            pending_ = std::async(std::launch::async, [this, pos, l = std::move(logits)]() { return row(pos, l); });
            return true;
        }
        bool wait(std::string& err) {
            if (!pending_.valid()) return true;
            if (!pending_.get()) { err = "ppl: reading a base row failed"; return false; }
            return true;
        }
        // the chunk is done: flush its lines and let the page cache drop the base rows it read
        bool finish(std::string& err) {
            const bool ok = wait(err);
            {
                std::lock_guard<std::mutex> lock(g_.out_mu_);
                if (g_.out_ != nullptr) std::fflush(g_.out_);
            }
            if (g_.fd_ >= 0) basalt::platform::advise_dontneed(g_.fd_, 0, 0);   // the rows this chunk read need not stay cached
            return ok;
        }

    private:
        // a stream row: its log probabilities, as score=N says
        bool stream_row(int64_t pos, const std::vector<float>& lg) {
            const int64_t V = vocab_;
            if (g_.out_ == nullptr || V <= 0 || pos < 0 || (size_t) (pos + 1) >= tok_.size() || (int64_t) lg.size() < V)
                return false;
            const int32_t tgt = tok_[(size_t) pos + 1];
            if (tgt < 0 || tgt >= V) return false;
            float maxv = lg[0];
            for (int64_t i = 1; i < V; ++i) maxv = std::max(maxv, lg[(size_t) i]);
            double sum = 0.0;
            for (int64_t i = 0; i < V; ++i) sum += std::exp(lg[(size_t) i] - maxv);
            const float lse = maxv + (float) std::log(sum);
            if (s_top_ == 0) {
                std::vector<float> lp((size_t) V);
                for (int64_t i = 0; i < V; ++i) lp[(size_t) i] = lg[(size_t) i] - lse;
                const int64_t p64 = pos;
                std::lock_guard<std::mutex> lock(g_.out_mu_);
                return std::fwrite(&p64, 8, 1, g_.out_) == 1 && std::fwrite(&tgt, 4, 1, g_.out_) == 1 &&
                       std::fwrite(lp.data(), 4, lp.size(), g_.out_) == lp.size();
            }
            std::vector<int32_t> ids((size_t) V);
            for (int64_t i = 0; i < V; ++i) ids[(size_t) i] = (int32_t) i;
            const size_t k = (size_t) std::min<int64_t>(s_top_, V);
            std::partial_sort(ids.begin(), ids.begin() + (std::ptrdiff_t) k, ids.end(), [&](int32_t a, int32_t b) {
                return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b);
            });
            std::lock_guard<std::mutex> lock(g_.out_mu_);
            bool ok = std::fprintf(g_.out_, "%lld\t%d\t%.6f\t%.6f", (long long) pos, tgt, lg[(size_t) tgt] - lse, lse) >= 0;
            for (size_t j = 0; j < k && ok; ++j)
                ok = std::fprintf(g_.out_, "\t%d:%.6f", ids[j], lg[(size_t) ids[j]] - lse) >= 0;
            return ok && std::fputc('\n', g_.out_) != EOF;
        }

        // the same arithmetic as llama-perplexity's KL-divergence pass
        bool row(int64_t pos, const std::vector<float>& lg) {
            if (stream_) return stream_row(pos, lg);
            const int64_t n_ctx = g_.n_ctx_, n_vocab = g_.n_vocab_;
            const int64_t r = pos - first(), rows = n_ctx - 1 - first();
            if (chunk_ < 0 || r < 0 || r >= rows || (size_t) (pos + 1) >= tok_.size() || (int64_t) lg.size() < n_vocab)
                return false;
            const int32_t tgt = tok_[(size_t) pos + 1];
            if (tgt < 0 || tgt >= n_vocab) return false;
            const uint64_t off = 20 + (uint64_t) g_.n_chunk_ * (uint64_t) n_ctx * 4 +
                                 ((uint64_t) chunk_ * (uint64_t) rows + (uint64_t) r) * (uint64_t) g_.row_u16_ * 2;
            base_.resize((size_t) g_.row_u16_);
            if (!g_.read_at(base_.data(), base_.size() * 2, off)) return false;
            float scale, min_lp;
            std::memcpy(&scale, base_.data(), 4);
            std::memcpy(&min_lp, base_.data() + 2, 4);
            const uint16_t* b = base_.data() + 4;
            const int64_t V = n_vocab;
            int64_t top = 0;
            for (int64_t i = 1; i < V; ++i)
                if (lg[(size_t) i] > lg[(size_t) top]) top = i;
            const float maxv = lg[(size_t) top];
            double sum = 0.0;
            for (int64_t i = 0; i < V; ++i) sum += std::exp(lg[(size_t) i] - maxv);
            const float lse = maxv + (float) std::log(sum);
            const double nll = lse - lg[(size_t) tgt];
            const double nll_base = -(scale * b[tgt] + min_lp);
            double kld = 0.0;
            int64_t top_b = 0;
            float lb_max = 0.0f;
            for (int64_t i = 0; i < V; ++i) {
                const float lb = scale * b[i] + min_lp;
                if (i == 0 || lb > lb_max) { lb_max = lb; top_b = i; }
                if (lb > -16.0f) kld += std::exp(lb) * (lb - lg[(size_t) i] + lse);
            }
            const double dlogp = std::fabs((double) (lg[(size_t) top_b] - lse) - (double) lb_max);
            std::lock_guard<std::mutex> lock(g_.out_mu_);
            return std::fprintf(g_.out_, "%d\t%lld\t%d\t%.6f\t%.6f\t%.7g\t%d\t%lld\t%lld\t%.6f\n", chunk_, (long long) pos, tgt, nll,
                                nll_base, kld, (int) (top == top_b), (long long) top, (long long) top_b, dlogp) >= 0;
        }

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
    static std::pair<std::string, std::string>& paths() {
        static std::pair<std::string, std::string> p;
        return p;
    }
    PplGate() {
        const char* base = paths().first.c_str();
        const char* out = paths().second.c_str();
        if (paths().second.empty()) return;
        out_ = basalt::platform::open_file_utf8(paths().second, "ab");
        if (out_ == nullptr) {
            basalt::log::error("basalt ppl", "cannot write %s", out);
            return;
        }
        if (paths().first.empty()) return;   // scoring a request's own stream only
        fd_ = basalt::platform::open_fd_utf8(paths().first);
        char magic[8];
        uint32_t n_ctx = 0;
        int32_t nv[2] = {0, 0};
        if (fd_ < 0 || !read_at(magic, 8, 0) || std::memcmp(magic, "_logits_", 8) != 0 || !read_at(&n_ctx, 4, 8) || !read_at(nv, 8, 12) ||
            n_ctx < 4 || nv[0] <= 0 || nv[1] <= 0) {
            basalt::log::error("basalt ppl", "%s is not a llama.cpp KL-divergence base", base);
            close_fd();
            return;
        }
        n_ctx_ = n_ctx;
        n_vocab_ = nv[0];
        n_chunk_ = nv[1];
        row_u16_ = 2 * ((n_vocab_ + 1) / 2) + 4;
    }
    ~PplGate() {
        if (out_ != nullptr) std::fclose(out_);
        close_fd();
    }
    void close_fd() {
        basalt::platform::close_fd(fd_);
        fd_ = -1;
    }
    bool read_at(void* dst, size_t bytes, uint64_t off) const {
        uint8_t* p = (uint8_t*) dst;
        while (bytes > 0) {
            const int64_t r = basalt::platform::pread(fd_, p, bytes, off);
            if (r <= 0) return false;
            p += r;
            off += (uint64_t) r;
            bytes -= (size_t) r;
        }
        return true;
    }

    friend struct Session;
    int fd_ = -1;
    std::FILE* out_ = nullptr;
    std::mutex out_mu_;   // one row at a time into the shared output, from any session
    int64_t n_ctx_ = 0, n_vocab_ = 0, n_chunk_ = 0, row_u16_ = 0;
};

}  // namespace basalt::program
