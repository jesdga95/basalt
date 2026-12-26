#include "basalt/model/image_pair.hpp"

#include <cstdio>
#include <new>
#include <string>
#include <vector>

using namespace basalt::model;

namespace {

class FakeSession final : public ModelSession {
public:
    Status pair_status = Status::NotImplemented;
    bool throw_pair = false;
    bool throw_single = false;
    bool pair_capable = false;
    int pair_calls = 0;
    std::vector<int> singles;

    Result decode_window(const DecodeRequest&) override { return {}; }
    Result prefill_chunk(const PrefillRequest&) override { return {}; }
    bool pairs_images() const override { return pair_capable; }
    Result encode_image(const uint8_t* data, size_t, std::vector<float>& rows, int& n, ImageGrid&) override {
        singles.push_back(*data);
        if (throw_single) throw std::bad_alloc();
        if (*data == 9) return {Status::Error, "single failed"};
        rows = {(float) *data};
        n = 1;
        return {};
    }
    Result encode_image_pair(const uint8_t*, size_t, const uint8_t*, size_t,
                             ImageEncoding& first, ImageEncoding& second) override {
        ++pair_calls;
        if (throw_pair) throw std::bad_alloc();
        if (pair_status == Status::Ok) {
            first.rows = {1}; first.n_rows = 1;
            second.rows = {2}; second.n_rows = 1;
        }
        return {pair_status, pair_status == Status::Error ? "pair failed" : "unsupported"};
    }
};

int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

}  // namespace

int main() {
    const uint8_t one = 1, two = 2, bad = 9;
    ImageEncoding a, b;
    FakeSession fast;
    fast.pair_status = Status::Ok;
    fast.pair_capable = true;
    CHECK(fast.pairs_images());
    Result r = try_encode_image_pair(fast, {&one, 1}, {&two, 1}, a, b);
    CHECK(r.ok() && fast.pair_calls == 1 && fast.singles.empty());
    CHECK(a.rows == std::vector<float>{1} && b.rows == std::vector<float>{2});

    FakeSession fallback;
    CHECK(!fallback.pairs_images());
    r = try_encode_image_pair(fallback, {&one, 1}, {&two, 1}, a, b);
    CHECK(r.status == Status::NotImplemented && fallback.pair_calls == 1 && fallback.singles.empty());
    std::vector<int> finished;
    r = encode_image_pair_serial(fallback, {&one, 1}, {&two, 1}, [&](int n, ImageEncoding image) {
        finished.push_back(n * 10 + (int) image.rows[0]);
        return true;
    });
    CHECK(r.ok());
    CHECK(fallback.singles == std::vector<int>({1, 2}));
    CHECK(finished == std::vector<int>({1, 12}));

    FakeSession pair_error;
    pair_error.pair_status = Status::Error;
    r = try_encode_image_pair(pair_error, {&one, 1}, {&two, 1}, a, b);
    CHECK(r.status == Status::Error && pair_error.singles.empty());

    FakeSession worker_exception;
    worker_exception.throw_pair = true;
    r = try_encode_image_pair(worker_exception, {&one, 1}, {&two, 1}, a, b);
    CHECK(r.status == Status::Error && worker_exception.pair_calls == 1 && worker_exception.singles.empty());

    FakeSession serial_error;
    finished.clear();
    r = encode_image_pair_serial(serial_error, {&one, 1}, {&bad, 1}, [&](int n, ImageEncoding image) {
        finished.push_back(n * 10 + (int) image.rows[0]);
        return true;
    });
    CHECK(r.status == Status::Error && serial_error.singles == std::vector<int>({1, 9}));
    CHECK(finished == std::vector<int>{1});  // first image's side effect precedes the bad second

    FakeSession serial_exception;
    serial_exception.throw_single = true;
    bool threw = false;
    try {
        (void) encode_image_pair_serial(serial_exception, {&one, 1}, {&two, 1}, [&](int, ImageEncoding) { return true; });
    } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw && serial_exception.singles == std::vector<int>{1});

    FakeSession stopped;
    finished.clear();
    r = encode_image_pair_serial(stopped, {&one, 1}, {&two, 1}, [&](int n, ImageEncoding) {
        finished.push_back(n);
        return false;
    });
    CHECK(r.status == Status::Error && stopped.singles == std::vector<int>{1} && finished == std::vector<int>{0});

    FakeSession finish_exception;
    threw = false;
    try {
        (void) encode_image_pair_serial(finish_exception, {&one, 1}, {&two, 1}, [&](int, ImageEncoding) -> bool {
            throw std::bad_alloc();
        });
    } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw && finish_exception.singles == std::vector<int>{1});

    FakeSession odd_tail;
    ImageEncoding only;
    r = encode_image_serial(odd_tail, {&two, 1}, only);
    CHECK(r.ok() && odd_tail.pair_calls == 0 && odd_tail.singles == std::vector<int>{2} && only.rows == std::vector<float>{2});
    return failures == 0 ? 0 : 1;
}
