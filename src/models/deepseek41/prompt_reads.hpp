// src/models/deepseek41/prompt_reads.hpp - the experts only the file holds, read for a prompt's layers with --low-ram.
//
// A layer of a prompt needs a good part of its file experts, and which ones is known only when its routing is. The drives
// are the slowest part, so they never wait here: the layer's experts are read first, and while there are none left to
// start, the ones the next layer will probably route to. A guess the routing does not confirm is dropped. The reads go
// around the file cache into the prompt path's pinned ring; a place is read again once the copy out of it is done.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {

class PromptReads {
public:
    struct Blob {
        int key = -1;                    ///< the caller's name for it, 0 .. keys - 1
        uint64_t off = 0, bytes = 0;     ///< in the file
        bool likely = false;             ///< a guess that take_guesses() may hand out
    };
    struct Landed {
        int key = -1, place = -1;
        const uint8_t* data = nullptr;
    };

    PromptReads() = default;
    ~PromptReads();
    PromptReads(const PromptReads&) = delete;
    PromptReads& operator=(const PromptReads&) = delete;

    /// `ring`: page-aligned pinned memory of `bytes`; `blob`: the largest read; `device`: the card the copies go to.
    bool open(const std::string& path, uint8_t* ring, size_t bytes, size_t blob, int keys, int device, std::string& err);
    bool is_open() const { return thread_.joinable(); }
    int places() const { return (int) place_.size(); }

    /// The experts a layer routed to. Guesses among them are kept, the other guesses are dropped.
    void want(const std::vector<Blob>& blobs);
    /// The experts the next layer may route to, likeliest first; read when nothing wanted is left to start.
    void guess(const std::vector<Blob>& blobs);
    /// Wanted experts that landed, each handed out once: at least `least`, at most `most`. False when a read failed.
    bool take(std::vector<Landed>& out, size_t least, size_t most);
    /// Likely guesses that landed, at most `most`, without waiting; they are the caller's as those of take() are.
    void take_guesses(std::vector<Landed>& out, size_t most);
    /// The copies out of these places are done when everything queued on `stream` until now is.
    bool release(const std::vector<Landed>& used, cudaStream_t stream);
    /// Forgets everything wanted and guessed (a prompt ended or failed). No copy out of the ring is running any more.
    void clear();

private:
    enum class State : uint8_t { Free, Reading, Landed, Taken };
    struct Place {
        State state = State::Free;
        bool wanted = false, likely = false, bad = false;
        int key = -1, left = 0;
        uint32_t skip = 0;
    };
    struct Release { cudaEvent_t ev; std::vector<int> places; };
    void run();
    void start_reads(std::unique_lock<std::mutex>& lk);
    void free_place(int p);
    void hand_out(std::deque<int>& from, std::vector<Landed>& out, size_t most);

    platform::DirectFile file_;
    uint8_t* ring_ = nullptr;
    size_t stride_ = 0;
    int device_ = 0;
    std::vector<Place> place_;
    std::vector<int> at_;                 ///< [key] its place, -1 when it has none
    std::vector<int> free_;
    std::deque<Blob> wanted_, guesses_;   ///< not started yet
    std::deque<int> landed_;              ///< wanted places not handed out yet
    std::deque<int> landed_guesses_;      ///< likely guesses not handed out yet
    std::deque<Release> out_;
    std::vector<cudaEvent_t> events_;
    int reading_ = 0;
    bool failed_ = false, quit_ = false;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
};

}  // namespace basalt::models::deepseek41
