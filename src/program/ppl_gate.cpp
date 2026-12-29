// src/program/ppl_gate.cpp - the perplexity gate's rows (ppl_gate.hpp).
#include "basalt/program/ppl_gate.hpp"

#include <future>

namespace basalt::program {

void PplGate::configure(const std::string& base, const std::string& out) {
    paths().first = base;
    paths().second = out;
}

PplGate& PplGate::get() {
    static PplGate g;
    return g;
}

bool PplGate::Session::begin(int chunk, const int64_t* ids, int64_t n, int64_t n_vocab, std::string& err) {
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

bool PplGate::Session::begin_stream(const int64_t* ids, int64_t n, int64_t first, int top, int64_t n_vocab, std::string& err) {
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

bool PplGate::Session::score(int64_t pos, std::vector<float>&& logits, std::string& err) {
    if (!wait(err)) return false;
    pending_ = std::async(std::launch::async, [this, pos, l = std::move(logits)]() { return row(pos, l); });
    return true;
}

bool PplGate::Session::wait(std::string& err) {
    if (!pending_.valid()) return true;
    if (!pending_.get()) { err = "ppl: reading a base row failed"; return false; }
    return true;
}

bool PplGate::Session::finish(std::string& err) {
    const bool ok = wait(err);
    {
        std::lock_guard<std::mutex> lock(g_.out_mu_);
        if (g_.out_ != nullptr) std::fflush(g_.out_);
    }
    if (g_.fd_ >= 0) basalt::platform::advise_dontneed(g_.fd_, 0, 0);   // the rows this chunk read need not stay cached
    return ok;
}

bool PplGate::Session::stream_row(int64_t pos, const std::vector<float>& lg) {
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

bool PplGate::Session::row(int64_t pos, const std::vector<float>& lg) {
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

std::pair<std::string, std::string>& PplGate::paths() {
    static std::pair<std::string, std::string> p;
    return p;
}

PplGate::PplGate() {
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

PplGate::~PplGate() {
    if (out_ != nullptr) std::fclose(out_);
    close_fd();
}

void PplGate::close_fd() {
    basalt::platform::close_fd(fd_);
    fd_ = -1;
}

bool PplGate::read_at(void* dst, size_t bytes, uint64_t off) const {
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

}  // namespace basalt::program
