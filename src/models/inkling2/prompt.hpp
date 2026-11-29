// src/models/inkling2/prompt.hpp - the prompt path of an Inkling 2 session: reads of more rows than a decode window, into
// the session's caches.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/model.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::inkling2 {

class DsparkHook;

/// The most rows one prompt chunk runs (the drafter's tap holds as many).
constexpr int kPromptChunk = 4096;
/// A read of more rows, with experts in RAM, runs chunks of up to this many while the card's copies leave room for their
/// buffers: every chunk of more than a thousand rows stages the spilled layers' experts again, so fewer chunks stage less.
constexpr int kWidePromptChunk = 8192;

class PromptRunner {
public:
    virtual ~PromptRunner() = default;
    /// Runs before the first chunk, once the read is known not to be stopped: what the caller must do before the chunks
    /// reuse the path's memory (false fails the read).
    using Prepare = std::function<bool()>;
    /// Reads r.tokens at r.pos.. into a session's caches and drafter, on its stream; `hist` takes each token read.
    virtual model::Result read(const model::PrefillRequest& r, std::vector<int32_t>& hist, const std::vector<VisitCache>& caches,
                               DsparkHook& dspark, void* stream, const Prepare& prepare) = 0;
    /// Reads `n` embedding rows (host fp32 [n][n_embd], taken as they are: no embedding norm) at pos..; `hist` takes `pad`
    /// for each row.
    virtual model::Result read_rows(const float* rows, int n, int64_t pos, int32_t pad, std::vector<int32_t>& hist,
                                    const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream,
                                    const Prepare& prepare) = 0;
    /// Copies the last read chunk's kept first-loop rows to `dst`, ending at the row the next token follows.
    virtual void loopcd_hb(float* dst, int rows, void* stream) = 0;
};

/// The prompt path every session of the model shares (one read at a time; each read syncs before it returns), set up on
/// `stream`; null when the build has none (a session then reads prompts a decode window at a time). With the drafter on, a
/// chunk fills the tap (up to kPromptChunk rows) and commits its rows' context, as a decode window does.
std::unique_ptr<PromptRunner> make_prompt(InklingModel& m, void* stream, std::string& err);

/// The device bytes of the prompt path (one for every session, including its loaned DSpark prompt tap when `drafter`
/// is on and the kept first-loop rows when `loopcd_hb` is on).
uint64_t prompt_bytes(const Geometry& g, bool drafter = false, bool loopcd_hb = false);

}  // namespace basalt::models::inkling2
