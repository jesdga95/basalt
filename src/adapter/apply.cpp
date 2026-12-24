// src/adapter/apply.cpp - see include/basalt/adapter/apply.hpp.
#include "basalt/adapter/apply.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::adapter {
namespace ka = kernels::adapter;

void window(const Bank& bank, int device, std::span<const Step> steps, const void* x, Num x_num, Num y_num, int rows,
            const int32_t* adapter, float* z, void* stream, int div) {
    ka::Dest dests[ka::kMaxDests];
    int n = 0, rank = 0, in = 0;
    if (steps.size() > (size_t) ka::kMaxDests) throw std::invalid_argument("adapter: too many places for one input");
    for (const Step& s : steps) {
        if (!bank.touches(s.place)) continue;
        const Place& p = bank.places().list[(size_t) s.place];
        in = p.in;
        dests[n++] = {bank.slots(s.place, device), s.y, s.ld, p.out};
        rank = std::max(rank, bank.rank(s.place));
    }
    if (n > 0) ka::window(x, x_num, in, in, dests, n, y_num, rows, {adapter, div, bank.stride()}, {z, rank}, stream);
}

void chunk(const Bank& bank, int device, int adapter, std::span<const Step> steps, const void* x, Num x_num, Num y_num,
           int64_t rows, float* z, void* stream) {
    if (adapter < 0) return;
    if (steps.size() > (size_t) ka::kMaxDests) throw std::invalid_argument("adapter: too many places for one input");
    ka::Dest dests[ka::kMaxDests];
    int n = 0, rank = 0, in = 0;
    for (const Step& s : steps) {
        const Factors* f = bank.host(s.place, adapter);
        if (f == nullptr) continue;
        const Place& p = bank.places().list[(size_t) s.place];
        in = p.in;
        dests[n++] = {bank.slots(s.place, device) + (size_t) adapter * (size_t) bank.stride(), s.y, s.ld, p.out};
        rank = std::max(rank, f->rank);
    }
    if (n > 0) ka::chunk(x, x_num, in, in, dests, n, y_num, rows, {z, rank}, stream);
}

uint64_t id_of(const Bank* bank, const std::string& name, bool& known) {
    const int at = bank != nullptr ? bank->find(name) : name.empty() ? Bank::kBase : Bank::kUnknown;
    known = at != Bank::kUnknown;
    return bank != nullptr ? bank->id(at) : 0;
}

bool decode_only_of(const Bank* bank, uint64_t id) {
    return bank != nullptr && bank->decode_only_by_id(id);
}

}  // namespace basalt::adapter
