// src/core/prompt_reads.cpp - see prompt_reads.hpp.
#include "basalt/core/prompt_reads.hpp"

#include <algorithm>

namespace basalt::core {
namespace {

constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr uint32_t kPiece = 1u << 20;   // one read
constexpr int kReading = 16;            // experts being read at once: enough to fill two striped drives
constexpr int kReaders = 8;             // threads that issue the reads where there is no io_uring

}  // namespace

PromptReads::~PromptReads() {
    if (thread_.joinable()) {
        clear();
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        file_.wake();
        thread_.join();
    }
    for (const Release& r : out_) cudaEventDestroy(r.ev);
    for (cudaEvent_t e : events_) cudaEventDestroy(e);
}

bool PromptReads::open(const std::string& path, uint8_t* ring, size_t bytes, size_t blob, int keys, int device, std::string& err) {
    stride_ = (blob + 2 * (kAlign - 1)) / kAlign * kAlign;
    const int n = ring ? (int) (bytes / stride_) : 0;
    if (n < 2 * kReading) {
        err = "the prompt ring is too small";
        return false;
    }
    if (!file_.open(path, err, kReaders)) return false;
    ring_ = ring;
    device_ = device;
    place_.assign((size_t) n, {});
    at_.assign((size_t) keys, -1);
    for (int i = n - 1; i >= 0; --i) free_.push_back(i);
    thread_ = std::thread([this] { run(); });
    return true;
}

void PromptReads::free_place(int p) {   // mu_ held
    Place& a = place_[(size_t) p];
    if (a.key >= 0 && at_[(size_t) a.key] == p) at_[(size_t) a.key] = -1;
    a = {};
    free_.push_back(p);
}

void PromptReads::want(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        guesses_.clear();
        landed_guesses_.clear();
        for (const Blob& b : blobs) {
            const int p = at_[(size_t) b.key];
            if (p < 0) {
                wanted_.push_back(b);
                continue;
            }
            Place& a = place_[(size_t) p];
            a.wanted = true;
            if (a.state == State::Landed) landed_.push_back(p);
        }
        for (int p = 0; p < (int) place_.size(); ++p) {   // the other guesses: a landed one makes room now, a flying one when it lands
            Place& a = place_[(size_t) p];
            if (a.wanted || a.key < 0 || a.state == State::Taken) continue;
            if (a.state == State::Landed) free_place(p);
            else if (at_[(size_t) a.key] == p) at_[(size_t) a.key] = -1;
        }
    }
    file_.wake();
}

void PromptReads::guess(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        guesses_.assign(blobs.begin(), blobs.end());
    }
    file_.wake();
}

bool PromptReads::take(std::vector<Landed>& out, size_t least, size_t most) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return failed_ || landed_.size() >= least; });
    if (failed_) return false;
    hand_out(landed_, out, most);
    return true;
}

void PromptReads::take_guesses(std::vector<Landed>& out, size_t most) {
    std::lock_guard<std::mutex> g(mu_);
    hand_out(landed_guesses_, out, most);
}

void PromptReads::hand_out(std::deque<int>& from, std::vector<Landed>& out, size_t most) {   // mu_ held
    for (; most > 0 && !from.empty(); --most) {
        const int p = from.front();
        from.pop_front();
        Place& a = place_[(size_t) p];
        a.state = State::Taken;
        at_[(size_t) a.key] = -1;   // the place is on its way out: a later read of the expert takes another
        out.push_back({a.key, p, ring_ + (size_t) p * stride_ + a.skip});
    }
}

bool PromptReads::release(const std::vector<Landed>& used, cudaStream_t stream) {
    if (used.empty()) return true;
    Release r{nullptr, {}};
    for (const Landed& l : used) r.places.push_back(l.place);
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!events_.empty()) {
            r.ev = events_.back();
            events_.pop_back();
        }
    }
    if (!r.ev && cudaEventCreateWithFlags(&r.ev, cudaEventDisableTiming) != cudaSuccess) return false;
    if (cudaEventRecord(r.ev, stream) != cudaSuccess) return false;
    {
        std::lock_guard<std::mutex> g(mu_);
        out_.push_back(std::move(r));
    }
    file_.wake();
    return true;
}

void PromptReads::clear() {
    std::unique_lock<std::mutex> lk(mu_);
    wanted_.clear();
    guesses_.clear();
    landed_.clear();
    landed_guesses_.clear();
    std::vector<uint8_t> leaving(place_.size(), 0);
    for (const Release& r : out_)
        for (int p : r.places) leaving[(size_t) p] = 1;
    for (int p = 0; p < (int) place_.size(); ++p) {
        Place& a = place_[(size_t) p];
        a.wanted = false;
        if (a.state == State::Landed || (a.state == State::Taken && !leaving[(size_t) p])) free_place(p);
        else if (a.state == State::Reading && at_[(size_t) a.key] == p) at_[(size_t) a.key] = -1;
    }
    failed_ = false;
}

void PromptReads::start_reads(std::unique_lock<std::mutex>& lk) {
    std::vector<platform::ReadRequest> reqs;
    while (reading_ < kReading && !free_.empty() && (!wanted_.empty() || !guesses_.empty())) {
        const bool guess = wanted_.empty();
        std::deque<Blob>& q = guess ? guesses_ : wanted_;
        const Blob b = q.front();
        q.pop_front();
        if (at_[(size_t) b.key] >= 0) continue;   // a guess of an expert that still has its place
        const int p = free_.back();
        free_.pop_back();
        Place& a = place_[(size_t) p];
        a.state = State::Reading;
        a.key = b.key;
        a.wanted = !guess;
        a.likely = b.likely;
        a.skip = (uint32_t) (b.off % kAlign);
        a.left = 0;
        at_[(size_t) b.key] = p;
        const uint64_t lo = b.off - a.skip, hi = (b.off + b.bytes + kAlign - 1) / kAlign * kAlign;
        uint8_t* const dst = ring_ + (size_t) p * stride_;
        for (uint64_t o = lo; o < hi;) {
            const uint64_t end = std::min<uint64_t>(hi, (o / kPiece + 1) * kPiece);
            reqs.push_back({o, dst + (o - lo), (uint32_t) (end - o), (uint64_t) p << 32 | (uint32_t) (end - o)});
            ++a.left;
            o = end;
        }
        ++reading_;
    }
    if (reqs.empty()) return;
    lk.unlock();
    std::string e;
    const size_t ok = file_.submit_batch(reqs.data(), reqs.size(), e);
    lk.lock();
    for (size_t i = ok; i < reqs.size(); ++i) {   // never issued: they end here, as failed
        Place& a = place_[(size_t) (reqs[i].tag >> 32)];
        a.bad = true;
        if (a.wanted) failed_ = true;   // an unissued guess is dropped without failing the caller's wanted reads
        if (--a.left > 0) continue;
        --reading_;
        free_place((int) (reqs[i].tag >> 32));
    }
    if (ok < reqs.size()) cv_.notify_all();
}

void PromptReads::run() {
    cudaSetDevice(device_);
    platform::Completion done[64];
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        while (!out_.empty() && cudaEventQuery(out_.front().ev) == cudaSuccess) {
            for (int p : out_.front().places) free_place(p);
            events_.push_back(out_.front().ev);
            out_.pop_front();
        }
        start_reads(lk);
        if (quit_ && reading_ == 0) return;
        const int timeout = out_.empty() ? -1 : 1;   // a finished copy sends no signal
        lk.unlock();
        const int n = file_.wait(done, 64, timeout);
        lk.lock();
        bool news = false;
        for (int i = 0; i < n; ++i) {
            if (done[i].tag == platform::DirectFile::WAKE_TAG) continue;
            const int p = (int) (done[i].tag >> 32);
            Place& a = place_[(size_t) p];
            // the last expert of the file may end inside its last page
            if (!done[i].ok || (done[i].bytes != (uint32_t) done[i].tag && done[i].bytes + kAlign <= (uint32_t) done[i].tag)) a.bad = true;
            if (--a.left > 0) continue;
            --reading_;
            if (a.bad && a.wanted) {
                failed_ = true;
                news = true;
            }
            if (a.bad || at_[(size_t) a.key] != p) {   // failed, or a guess the routing dropped
                free_place(p);
                continue;
            }
            a.state = State::Landed;
            if (a.wanted) {
                landed_.push_back(p);
                news = true;
            } else if (a.likely) {
                landed_guesses_.push_back(p);
            }
        }
        if (news) cv_.notify_all();
    }
}

}  // namespace basalt::core
