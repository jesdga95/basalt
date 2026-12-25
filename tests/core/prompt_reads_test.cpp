// tests/core/prompt_reads_test.cpp - PromptReads against a file of random bytes: wanted experts, right and wrong
// guesses, copies to the card before a place is read again, a read past the end of the file, and a prompt that stops midway.
#include "basalt/core/prompt_reads.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::core;

namespace {
int bad = 0;
void check(bool ok, const char* what) {
    if (!ok) ++bad, std::printf("FAILED: %s\n", what);
}
}  // namespace

int main() {
    int n_gpu = 0;
    if (cudaGetDeviceCount(&n_gpu) != cudaSuccess || n_gpu == 0) return 77;
    constexpr int kLayers = 12, kExperts = 120, kPlaces = 40;
    constexpr size_t kBlob = 700 * 1024 + 256, kHead = 1234 * 512;   // neither starts on a page
    std::mt19937_64 rng(7);
    std::vector<uint8_t> bytes(kHead + (size_t) kLayers * kExperts * kBlob);
    for (size_t i = 0; i + 8 <= bytes.size(); i += 8) {
        const uint64_t v = rng();
        std::memcpy(&bytes[i], &v, 8);
    }
    const auto path = std::filesystem::temp_directory_path() / ("prompt_reads_test." + std::to_string(rng()));
    std::ofstream(path, std::ios::binary).write((const char*) bytes.data(), (std::streamsize) bytes.size());
    const auto blob = [&](int l, int e, bool likely) {
        return PromptReads::Blob{l * kExperts + e, kHead + (size_t) (l * kExperts + e) * kBlob, kBlob, likely};
    };

    uint8_t *ring = nullptr, *card = nullptr;
    const size_t ring_bytes = (size_t) kPlaces * (kBlob + 8192);
    cudaStream_t st = nullptr;
    if (cudaMallocHost((void**) &ring, ring_bytes) != cudaSuccess || cudaMalloc((void**) &card, (size_t) kExperts * kBlob) != cudaSuccess ||
        cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return 77;
    {
        PromptReads r;
        std::string err;
        check(!r.open(path.string(), ring, kBlob, kBlob, kLayers * kExperts, 0, err), "a ring of one place is refused");
        check(r.open(path.string(), ring, ring_bytes, kBlob, kLayers * kExperts, 0, err), err.c_str());
        std::vector<uint8_t> back((size_t) kExperts * kBlob);
        std::vector<int> guess;
        long early = 0;
        for (int round = 0; round < 3; ++round) {
            for (int l = 0; l < kLayers; ++l) {
                // guesses of this layer that were handed out before its routing came
                std::set<int> have;
                std::vector<PromptReads::Landed> got;
                const auto to_card = [&] {
                    for (const auto& g : got) {
                        check(g.key / kExperts == l, "only this layer's experts are handed out");
                        check(have.insert(g.key % kExperts).second, "an expert is handed out once");
                        cudaMemcpyAsync(card + (size_t) (g.key % kExperts) * kBlob, g.data, kBlob, cudaMemcpyHostToDevice, st);
                    }
                    check(r.release(got, st), "release");
                    got.clear();
                };
                if (round > 0 && !guess.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(rng() % 4));
                    r.take_guesses(got, rng() % 12);
                    early += (long) got.size();
                    to_card();
                }
                std::set<int> used;
                for (int e = 0; e < kExperts; ++e)
                    if (rng() % 3 != 0) used.insert(e);
                std::vector<PromptReads::Blob> want;
                for (int e : used)
                    if (!have.count(e)) want.push_back(blob(l, e, false));
                r.want(want);
                guess.clear();
                for (int e = 0; e < kExperts && l + 1 < kLayers; ++e) guess.push_back(e);
                std::shuffle(guess.begin(), guess.end(), rng);
                std::vector<PromptReads::Blob> next;
                for (int e : guess) next.push_back(blob(l + 1, e, rng() % 4 != 0));
                r.guess(next);
                for (size_t left = want.size(); left > 0;) {
                    if (!r.take(got, 1, 1 + rng() % 16)) { check(false, "take"); break; }
                    left -= got.size();
                    to_card();
                }
                cudaMemcpyAsync(back.data(), card, back.size(), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                for (int e : used) {
                    check(have.count(e) == 1, "every wanted expert came");
                    check(std::memcmp(&back[(size_t) e * kBlob], &bytes[blob(l, e, false).off], kBlob) == 0, "the bytes are the file's");
                }
            }
            if (round == 1) {   // a prompt that ends with reads flying, places handed out and guesses waiting
                std::vector<PromptReads::Blob> want;
                for (int e = 0; e < kExperts; ++e) want.push_back(blob(3, e, false));
                r.want(want);
                std::vector<PromptReads::Landed> got;
                check(r.take(got, 3, 5), "take before the stop");
                r.clear();
                guess.clear();
            }
        }
        check(early > 0, "some guesses were handed out before the routing");
        // past the end of the file: the read fails, the caller hears of it, and the reader works on after clear()
        std::vector<PromptReads::Landed> got;
        r.want({blob(0, 1, false), {5, bytes.size() + (1u << 20), kBlob, false}});
        check(!r.take(got, 2, 2), "a read past the end fails");
        r.clear();
        r.want({blob(0, 7, false)});
        got.clear();
        check(r.take(got, 1, 1) && std::memcmp(got[0].data, &bytes[blob(0, 7, false).off], kBlob) == 0, "it reads on after a failure");
        cudaStreamSynchronize(st);
    }
    {
        // A ring that is not page aligned makes every request invalid. Unissued guesses are dropped without failing the
        // caller's wanted reads; only a wanted request that cannot be read fails take().
        PromptReads d;
        std::string err;
        check(d.open(path.string(), ring + 1, ring_bytes, kBlob, kLayers * kExperts, 0, err), err.c_str());
        std::vector<PromptReads::Blob> guesses;
        for (int e = 0; e < kExperts; ++e) guesses.push_back(blob(0, e, true));
        d.guess(guesses);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        std::vector<PromptReads::Landed> got;
        check(d.take(got, 0, 1), "failed guesses do not poison an unrelated take");
        d.want({blob(0, 1, false)});
        got.clear();
        check(!d.take(got, 1, 1), "a wanted read that cannot be issued fails take");
        d.clear();
        check(d.take(got, 0, 1), "take works again after clear");
    }
    std::filesystem::remove(path);
    cudaStreamDestroy(st);
    cudaFree(card);
    cudaFreeHost(ring);
    std::printf("prompt_reads_test: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
