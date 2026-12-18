// sfnx's stdin (tools/sfnx.cpp): the control lines that act at once (STOP/BSTOP/BYIELD, and the batch front end's
// held prompts PROMPTI/PMATCH/PFREE) and the queue of the rest, with the request numbers that tie each flag to the
// request it is for. Plain C++ (tools/sfnx_input_test.cpp tests it without a GPU)
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace sfnx {

constexpr int MAX_SLOTS = 8;

// stdin: STOP, BSTOP <slot> and BYIELD <slot> act the moment they arrive; every other line is queued with its number
// (request lines are counted in arrival order). A flag holds the number of the latest request it is for, so nothing ever
// clears it and one sent before a request's line never acts on that request, while one sent after does however long
// the request waits in the queue: STOP is for the latest request line in and no other (the front end sends a request's
// line and its STOP under one control lock, so the latest line is the request it means; an older one still queued is
// another client's), BSTOP <slot> and BYIELD <slot> for that slot's latest BGEN / BGENI, and BYIELD also for the latest
// GEN / GENI (a solo read gives way, its part read waiting in the slot named)
struct Input {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<std::string, long>> lines;
    bool eof = false;
    long seq = 0;       // request lines queued (under mu)
    long running = 0;   // the request the engine is on (begin / end; under mu), 0: none
    // the reader's own: the numbers of the latest GEN / GENI and of each slot's latest BGEN / BGENI
    long solo_seq = 0, slot_seq[MAX_SLOTS] = {};
    std::atomic<long> stop_upto{0}, solo_yield_upto{0}, bstop_upto[MAX_SLOTS], yield_upto[MAX_SLOTS];
    std::atomic<int> solo_yield_slot{-1};
    // STOP for the running request, as Session::generate takes it: set by begin() and by a STOP while it runs
    std::atomic<bool> stop_now{false};
    // held prompts (`PROMPTI`/`PMATCH`/`PFREE`): ids sent once, then named by handle in BGEN; the server's batch
    // path uses them. The prompt store is shared by the reader thread (answers at once) and the main loop (resolves a
    // BGEN's #handle).
    struct Prompt {
        std::vector<int> ids;
        bool media = false;
    };
    std::map<uint64_t, Prompt> prompts;
    mutable std::mutex prompt_mu;
    uint64_t next_prompt = 0;
    int prompt_slots = 0;   // the batch slots a PMATCH reply names
    std::function<void(const std::string&)> respond;   // the output line writer (says with the engine's lock)
    Input() {
        for (int i = 0; i < MAX_SLOTS; ++i) {
            bstop_upto[i] = 0;
            yield_upto[i] = 0;
        }
    }
    void run(std::istream& is = std::cin) {
        std::string line;
        auto reply = [&](const std::string& s) {
            if (respond) respond(s);
            else {
                std::printf("%s\n", s.c_str());
                std::fflush(stdout);
            }
        };
        while (std::getline(is, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("PROMPTI", 0) == 0) {
                std::string rest = line.substr(7);
                auto skip = [&](std::string& s) {
                    size_t i = 0;
                    while (i < s.size() && s[i] == ' ') ++i;
                    s.erase(0, i);
                };
                skip(rest);
                bool media = false;
                if (rest.rfind("img", 0) == 0 && (rest.size() == 3 || rest[3] == ' ')) {
                    media = true;
                    rest.erase(0, 3);
                    skip(rest);
                }
                std::vector<int> ids;
                bool ok = !rest.empty();
                for (size_t p = 0; ok && p < rest.size();) {
                    const size_t q = rest.find(',', p);
                    const std::string item = rest.substr(p, q == std::string::npos ? std::string::npos : q - p);
                    char* end = nullptr;
                    errno = 0;
                    const long long v = std::strtoll(item.c_str(), &end, 10);
                    if (errno != 0 || item.empty() || !end || *end != '\0' || v < 0 || v > 0x7fffffffLL) { ok = false; break; }
                    ids.push_back((int) v);
                    p = q == std::string::npos ? rest.size() : q + 1;
                }
                if (!ok || ids.empty()) {
                    reply("PROMPT ERR bad request: PROMPTI needs comma-separated token ids");
                    continue;
                }
                uint64_t handle;
                size_t n = ids.size();
                {
                    std::lock_guard<std::mutex> lk(prompt_mu);
                    handle = ++next_prompt;
                    prompts[handle] = Prompt{std::move(ids), media};
                }
                reply("PROMPT " + std::to_string(handle) + " " + std::to_string(n));
                continue;
            }
            if (line.rfind("PMATCH ", 0) == 0 || line.rfind("PFREE ", 0) == 0) {
                const bool match = line.rfind("PMATCH ", 0) == 0;
                const std::string rest = line.substr(match ? 7 : 6);
                char* end = nullptr;
                errno = 0;
                const unsigned long long h = std::strtoull(rest.c_str(), &end, 10);
                if (errno != 0 || !end || *end != '\0' || h == 0) {
                    reply("ERR PMATCH/PFREE: bad prompt handle");
                    continue;
                }
                bool found = false;
                {
                    std::lock_guard<std::mutex> lk(prompt_mu);
                    if (match) found = prompts.find((uint64_t) h) != prompts.end();
                    else prompts.erase((uint64_t) h);
                }
                if (!match) continue;
                if (!found) {
                    reply("ERR the held prompt is gone");
                    continue;
                }
                std::string out = "PMATCH " + std::to_string(h);
                for (int i = 0; i < prompt_slots; ++i) out += " 0:0";   // the server's cache hints are advisory here
                reply(out);
                continue;
            }
            if (line == "STOP") {
                std::lock_guard<std::mutex> lk(mu);
                stop_upto = seq;
                if (running > 0 && running == seq) stop_now = true;
                continue;
            }
            int slot = -1;
            if (std::sscanf(line.c_str(), "BSTOP %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) bstop_upto[slot] = slot_seq[slot];
                else std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d): nothing stopped\n", line.c_str(), slot, MAX_SLOTS - 1);
                continue;
            }
            if (std::sscanf(line.c_str(), "BYIELD %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) {
                    yield_upto[slot] = slot_seq[slot];
                    solo_yield_slot = slot;   // before the number: whoever sees the number sees this slot or a later one
                    solo_yield_upto = solo_seq;
                } else {
                    std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d): nothing yields\n", line.c_str(), slot, MAX_SLOTS - 1);
                }
                continue;
            }
            const std::string cmd = line.substr(0, line.find(' '));
            const bool request = cmd == "GEN" || cmd == "GENI" || cmd == "BGEN" || cmd == "BGENI";
            std::lock_guard<std::mutex> lk(mu);
            long n = 0;
            if (request) {
                n = ++seq;
                if (cmd == "GEN" || cmd == "GENI") solo_seq = n;
                else if (std::sscanf(line.c_str() + cmd.size(), " %d", &slot) == 1 && slot >= 0 && slot < MAX_SLOTS)
                    slot_seq[slot] = n;
            }
            lines.emplace_back(line, n);
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    }
    // the next queued line and its request number (0: not a request): waiting for one (at most `most`) when wait, else
    // only if one is there
    bool next(std::string& line, long& n, bool wait, std::chrono::milliseconds most = std::chrono::milliseconds::max()) {
        std::unique_lock<std::mutex> lk(mu);
        if (wait && most == std::chrono::milliseconds::max()) cv.wait(lk, [&] { return !lines.empty() || eof; });
        else if (wait) cv.wait_for(lk, most, [&] { return !lines.empty() || eof; });
        if (lines.empty()) return false;
        line = std::move(lines.front().first);
        n = lines.front().second;
        lines.pop_front();
        return true;
    }
    bool closed() {
        std::lock_guard<std::mutex> lk(mu);
        return eof && lines.empty();
    }
    // the engine starts on request n / is done with it (stop_now follows STOP for it in between)
    void begin(long n) {
        std::lock_guard<std::mutex> lk(mu);
        running = n;
        stop_now = stop_upto == n;
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        running = 0;
        stop_now = false;
    }
    bool bstopped(int slot, long n) const { return bstop_upto[slot] >= n; }
    bool yielded(int slot, long n) const { return yield_upto[slot] >= n; }
    // the slot a BYIELD named for solo request n, -1: none came for it
    int solo_yield(long n) const { return solo_yield_upto >= n ? solo_yield_slot.load() : -1; }
    // the held prompts' ids: copied under the lock (a BGEN names one by #handle)
    bool prompt_ids(uint64_t handle, std::vector<int>& out) const {
        std::lock_guard<std::mutex> lk(prompt_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) return false;
        out = it->second.ids;
        return true;
    }
};

// begin() for a request, end() however its handling returns
struct Running {
    Input& in;
    Running(Input& i, long n) : in(i) { in.begin(n); }
    ~Running() { in.end(); }
};

}  // namespace sfnx
