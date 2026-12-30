#include "token_mixture.hpp"
#include "basalt/platform/clock.hpp"
#include <limits>
#include <string>

using namespace basalt;
using namespace basalt::program::serve;

int main() {
    using Term = core::TokenMixture::Term;
    const std::vector<int64_t> ids{0, 3, 2, 91, 7, 4};
    std::vector<core::TokenMixture> rows;
    const auto read = [&](int pos, int primary, int count, std::initializer_list<Term> terms) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string path = "token-mixture-" + std::to_string(stamp);
        std::FILE* file = std::fopen(path.c_str(), "w+bx");
        if (!file) return false;
        const int32_t hdr[] = {kMixtureMagic, pos, primary, count, 0};
        const bool written = std::fwrite(terms.begin(), sizeof(Term), terms.size(), file) == terms.size();
        std::rewind(file);
        const bool ok = written && read_mixture(file, hdr, ids, 100, 91, 92, rows);
        std::fclose(file);
        std::remove(path.c_str());
        return ok;
    };

    const float nan = std::numeric_limits<float>::quiet_NaN();
    if (read(-1, 0, 1, {{0, 1}}) || read(5, 4, 1, {{4, 1}}) || read(1, 2, 1, {{2, 1}}) ||
        read(1, 3, 9, {{3, 1}}) || read(1, 3, 2, {{3, 1}}) || read(1, 3, 1, {{3, nan}}) ||
        read(1, 3, 1, {{3, .2f}}) || read(1, 3, 1, {{4, 1}}) || read(1, 3, 2, {{3, .5f}, {3, .5f}}) ||
        read(1, 3, 2, {{3, .5f}, {100, .5f}}) || read(3, 91, 1, {{91, 1}}) ||
        read(1, 3, 2, {{3, .5f}, {92, .5f}}) || !rows.empty()) return 1;
    if (!read(1, 3, 2, {{5, .25f}, {3, .75f}}) || read(1, 3, 1, {{3, 1}}) ||
        read(0, 0, 1, {{0, 1}}) || !read(4, 7, 2, {{7, .5f}, {2, .5f}}) || rows.size() != 2) return 2;

    // The same rows in a full pass, separate ranks, short tails and single-row pieces. The picture and final id stay intact.
    const float expected[] = {0, 3.5f, 2, 91, 4.5f, 4};
    for (int width : {2048, 2560, 3072, 6656}) {
        std::vector<float> values(ids.size() * width), scratch(width);
        const auto gather = [width](int32_t id, float* x) {
            for (int j = 0; j < width; ++j) x[j] = (float) (id + j);
            return true;
        };
        for (int step : {5, 3, 4, 1}) {
            for (size_t i = 0; i < ids.size(); ++i) gather((int32_t) ids[i], values.data() + i * width);
            const int end = (int) ids.size() - 1;
            for (int base = 0; base < end; base += step) {
                const auto chunk = core::mixtures_in(rows, base, std::min(end, base + step));
                if (!core::mix_token_rows(chunk, base, width, values.data() + base * width, scratch.data(), gather,
                        [width](float* x, float w) { for (int j = 0; j < width; ++j) x[j] *= w; },
                        [width](float* x, const float* y) { for (int j = 0; j < width; ++j) x[j] += y[j]; })) return 3;
            }
            for (size_t i = 0; i < ids.size(); ++i)
                for (int j = 0; j < width; ++j) if (values[i * width + j] != expected[i] + (float) j) return 4;
        }
    }

    struct Key { int64_t start; uint64_t hash; };
    const auto keys = [&] {
        std::vector<Key> out{{3, 123}};
        add_mixture_keys(out, rows, [](const void* buf, size_t n, uint64_t seed) {
            const auto* p = static_cast<const unsigned char*>(buf);
            while (n--) seed = seed * 31 + *p++;
            return seed;
        });
        return out;
    };
    const auto before = keys();
    rows[1].terms[0].weight = .75f;
    rows[1].terms[1].weight = .25f;
    const auto after = keys();
    if (before.size() != 3 || before[0].start != 1 || before[1].start != 3 || before[2].start != 4 ||
        before[0].hash != after[0].hash || after[1].hash != 123 || before[2].hash == after[2].hash) return 5;
}
