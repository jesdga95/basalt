// src/models/hy4flash/kernels/kernels_parity_sum.cpp - the two ways a prompt sums a token's weighted expert rows, against
// a double reference: weighted_sum_tokens in router-slot order, and accum_weighted_rows expert by expert in the order
// the batches run, alone or as two subtotals (main and peer card) that add_vectors joins. The orders round differently,
// so each is held to the error bound of a K-term FP32 sum, on plain rows and on rows that nearly cancel.
#include "kernels_parity_common.hpp"

#include "../stq_accum.hpp"
#include "basalt/models/hy4flash/kernels.hpp"

#include <numeric>
#include <string>

using namespace basalt::models::hy4flash;
namespace stq = basalt::prefill::stq;

namespace hy4flash_kernels_parity_detail {
namespace {

constexpr int kTokens = 96, kSlots = 16, kWidth = 1536, kExperts = 64;

struct SumCase {
    std::vector<float> rows, w;     // rows [token * K + slot][width], w [token * K + slot]
    std::vector<int32_t> expert;    // the expert of each slot
    std::vector<double> ref, mag;   // sum and sum of magnitudes of the exact products
};

SumCase make_case(std::mt19937& gen, bool sorted, bool cancel) {
    SumCase c;
    const size_t pairs = (size_t) kTokens * kSlots;
    c.rows.resize(pairs * kWidth);
    c.w.resize(pairs);
    c.expert.resize(pairs);
    c.ref.assign((size_t) kTokens * kWidth, 0.0);
    c.mag.assign((size_t) kTokens * kWidth, 0.0);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::uniform_real_distribution<float> uniform(0.05f, 1.f);
    std::vector<int32_t> ids(kExperts), slots(kSlots);
    for (int t = 0; t < kTokens; ++t) {
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), gen);
        if (sorted) std::sort(ids.begin(), ids.begin() + kSlots);
        for (int k = 0; k < kSlots; ++k) {
            c.expert[(size_t) t * kSlots + k] = ids[(size_t) k];
            c.w[(size_t) t * kSlots + k] = uniform(gen);
        }
        // Random slot pairs: the second row of each cancels the first one's product down to about 1e-5 of it.
        std::iota(slots.begin(), slots.end(), 0);
        std::shuffle(slots.begin(), slots.end(), gen);
        for (int j = 0; j < kSlots; ++j) {
            const size_t p = (size_t) t * kSlots + (size_t) slots[(size_t) j];
            const size_t q = (size_t) t * kSlots + (size_t) slots[(size_t) (j & ~1)];
            const float back = -c.w[q] / c.w[p];
            for (int i = 0; i < kWidth; ++i)
                c.rows[p * kWidth + i] = cancel && (j & 1) ? c.rows[q * kWidth + i] * back * (1.f + 1e-5f * normal(gen))
                                                           : normal(gen);
        }
        for (int k = 0; k < kSlots; ++k) {
            const size_t p = (size_t) t * kSlots + k;
            for (int i = 0; i < kWidth; ++i) {
                const double v = (double) c.w[p] * (double) c.rows[p * kWidth + i];
                c.ref[(size_t) t * kWidth + i] += v;
                c.mag[(size_t) t * kWidth + i] += std::fabs(v);
            }
        }
    }
    return c;
}

// The experts of `order` one after another, as the prompt's batches launch them. No token repeats inside one expert.
void accumulate(const SumCase& c, const std::vector<int32_t>& order, const float* d_w, float* acc) {
    cudaMemset(acc, 0, (size_t) kTokens * kWidth * sizeof(float));
    // With 16 slots spread over eight batches, each token must recur in at least one batch.
    constexpr size_t group = 8;
    static_assert(kSlots > (kExperts + group - 1) / group);
    for (size_t first = 0; first < order.size(); first += group) {
        stq::Batch b;
        std::vector<int32_t> tok, pair;
        std::vector<float> rows;
        for (size_t j = first; j < std::min(first + group, order.size()); ++j) {
            const int32_t start = (int32_t) tok.size();
            for (int p = 0; p < kTokens * kSlots; ++p) {
                if (c.expert[(size_t) p] != order[j]) continue;
                tok.push_back(p / kSlots);
                pair.push_back(p);
                const auto row = c.rows.begin() + (ptrdiff_t) p * kWidth;
                rows.insert(rows.end(), row, row + kWidth);
            }
            if ((int32_t) tok.size() == start) continue;
            b.row0[b.n] = start;
            b.n_rows[b.n++] = (int32_t) tok.size() - start;
        }
        if (tok.empty()) continue;
        float* const d_rows = dev(rows);
        int32_t *const d_tok = dev(tok), *const d_pair = dev(pair);
        stq::RunArgs args;
        args.dm = d_rows;
        args.src_ids = d_tok;
        args.n_embd = kWidth;
        accum_pair1_batch(b, args, acc, d_w, d_pair, nullptr);
        cudaDeviceSynchronize();
        cudaFree(d_rows); cudaFree(d_tok); cudaFree(d_pair);
    }
}

// Error in units of 2^-24 * sum |w * row|. A K-term sum of rounded products, joined from two parts, stays under K + 2.
double check_sum(const char* what, const SumCase& c, const std::vector<float>& got) {
    double worst = 0, sq = 0, ref_sq = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs((double) got[i] - c.ref[i]);
        const double units = err / std::max(std::ldexp(c.mag[i], -24), 1e-300);
        worst = std::isfinite(units) ? std::max(worst, units) : INFINITY;
        sq += err * err;
        ref_sq += c.ref[i] * c.ref[i];
    }
    const double rel = std::sqrt(sq / ref_sq);
    const bool ok = worst <= kSlots + 2;
    std::printf("  %-28s worst %.2f of %d units  rel rms %.3e  %s\n", what, worst, kSlots + 2, rel, ok ? "ok" : "FAIL");
    failures += !ok;
    return rel;
}

void run_case(std::mt19937& gen, const char* label, bool sorted, bool cancel) {
    std::printf("weighted sum order, %s\n", label);
    const SumCase c = make_case(gen, sorted, cancel);
    const size_t n = (size_t) kTokens * kWidth;
    std::vector<int32_t> map((size_t) kTokens * kSlots);
    std::iota(map.begin(), map.end(), 0);
    float *const d_rows = dev(c.rows), *const d_w = dev(c.w), *const main_acc = devf(n), *const peer_acc = devf(n);
    int32_t* const d_map = dev(map);

    weighted_sum_tokens(d_rows, d_map, d_w, kTokens, kSlots, kWidth, main_acc, nullptr);
    const std::vector<float> slot_order = host(main_acc, n);
    const double base = check_sum("router slots", c, slot_order);

    std::vector<int32_t> order(kExperts);
    std::iota(order.begin(), order.end(), 0);
    double worst = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const std::string name = pass == 0 ? "experts ascending" : "experts shuffled " + std::to_string(pass);
        if (pass > 0) std::shuffle(order.begin(), order.end(), gen);
        accumulate(c, order, d_w, main_acc);
        const std::vector<float> one = host(main_acc, n);
        worst = std::max(worst, check_sum(name.c_str(), c, one));
        if (pass == 0 && sorted) {   // slot order and expert order are the same order here
            const bool same = std::memcmp(one.data(), slot_order.data(), n * sizeof(float)) == 0;
            std::printf("  %-28s %s\n", "same order, same bits", same ? "bitwise" : "DIFFERENT");
            failures += !same;
        }
        const auto cut = order.begin() + kExperts / 3;
        accumulate(c, {order.begin(), cut}, d_w, peer_acc);
        accumulate(c, {cut, order.end()}, d_w, main_acc);
        add_vectors(main_acc, peer_acc, main_acc, (int) n, nullptr);
        cudaDeviceSynchronize();
        worst = std::max(worst, check_sum((name + " + peer").c_str(), c, host(main_acc, n)));
    }
    std::printf("  largest rel rms over router slots: %.3fx\n", worst / base);
    cudaFree(d_rows); cudaFree(d_w); cudaFree(main_acc); cudaFree(peer_acc); cudaFree(d_map);
}

}  // namespace

void test_weighted_sum_order() {
    std::mt19937 gen(5087);   // its own generator: the other tests keep their rows and output hashes
    run_case(gen, "slots sorted by expert", true, false);
    run_case(gen, "permuted routing", false, false);
    run_case(gen, "permuted routing, cancelling rows", false, true);
}

}  // namespace hy4flash_kernels_parity_detail
