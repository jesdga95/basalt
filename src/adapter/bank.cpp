// src/adapter/bank.cpp - see include/basalt/adapter/bank.hpp.
#include "basalt/adapter/bank.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace basalt::adapter {

Bank::~Bank() {
    for (auto& [device, card] : cards_) {
        const core::OnDevice on(device);
        for (void* p : card.owned) cudaFree(p);
    }
}

bool Bank::read(Places places, const std::vector<Named>& named, std::string& err) {
    places_ = std::move(places);
    ranks_.assign(places_.list.size(), 0);
    biased_.assign(places_.list.size(), false);
    for (const Named& n : named) {
        Adapter a;
        if (!adapter::read(n.files, places_, std::numeric_limits<uint64_t>::max(), a, err)) return false;
        a.decode_only = n.decode_only;
        if (a.decode_only) {
            if (!validate_decode_only(a, places_, n.name, err)) return false;
            a.id = basalt::adapter::decode_only_id(a.id);
        }
        for (const Factors& f : a.at) {
            ranks_[(size_t) f.place] = std::max(ranks_[(size_t) f.place], f.rank);
            if (!f.bias.empty()) biased_[(size_t) f.place] = true;
            if (places_.list[(size_t) f.place].experts > 0) experts_ = true;
            else max_rank_ = std::max(max_rank_, f.rank);
        }
        names_.push_back(n.name);
        adapters_.push_back(std::move(a));
    }
    return true;
}

bool Bank::upload(std::string& err) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "adapters: no current device"; return false; }
    Card& card = cards_[device];
    if (card.table != nullptr) return true;
    card.rows.assign(adapters_.size() * places_.list.size(), {});
    return place(card, device, false, 0, 0, err);
}

bool Bank::upload_experts(int64_t first, int64_t last, std::string& err) {
    if (!experts_) return true;
    if (!upload(err)) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "adapters: no current device"; return false; }
    return place(cards_[device], device, true, first, last, err);
}

bool Bank::place(Card& card, int device, bool experts, int64_t first, int64_t last, std::string& err) {
    const size_t P = places_.list.size();
    const auto take = [&](size_t bytes, const void* from) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        card.owned.push_back(p);
        return core::device_copy(p, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? p : nullptr;
    };
    const auto fail = [&] {
        err = "adapters: their factors do not fit CUDA" + std::to_string(device) + " (" + cudaGetErrorString(cudaGetLastError()) + ")";
        return false;
    };
    uint64_t bytes = 0;
    for (size_t a = 0; a < adapters_.size(); ++a)
        for (const Factors& f : adapters_[a].at) {
            const Place& at = places_.list[(size_t) f.place];
            kernels::adapter::Factors& row = card.rows[a * P + (size_t) f.place];
            if ((at.experts > 0) != experts || (experts && (at.layer < first || at.layer >= last)) || row.rank != 0) continue;
            if (f.rank > 0) {
                row.a = take(f.a.size(), f.a.data());
                row.b = take(f.b.size(), f.b.data());
                if (row.a == nullptr || row.b == nullptr) return fail();
            }
            if (!f.bias.empty()) {
                row.bias = static_cast<const float*>(take(f.bias.size() * sizeof(float), f.bias.data()));
                if (row.bias == nullptr) return fail();
            }
            row.scale = f.scale;
            row.rank = f.rank;
            row.type = f.type;
            bytes += f.a.size() + f.b.size() + f.bias.size() * sizeof(float);
        }
    const size_t table = card.rows.size() * sizeof card.rows[0];
    if (card.table == nullptr) card.table = static_cast<kernels::adapter::Factors*>(take(table, card.rows.data()));
    else if (core::device_copy(card.table, card.rows.data(), table, cudaMemcpyHostToDevice) != cudaSuccess) return fail();
    if (card.table == nullptr) return fail();
    if (bytes > 0)
        log::info("basalt adapter", "CUDA%d holds %.1f MiB of %sfactors for %zu adapter%s", device, (double) bytes / 1048576.0,
                  experts ? "routed experts' " : "", adapters_.size(), adapters_.size() == 1 ? "" : "s");
    return true;
}

int Bank::find(const std::string& name) const {
    for (size_t i = 0; i < names_.size(); ++i)
        if (names_[i] == name) return (int) i;
    return name.empty() ? kBase : kUnknown;
}

int Bank::by_id(uint64_t id) const {
    if (id == 0) return kBase;
    for (size_t i = 0; i < adapters_.size(); ++i)
        if (adapters_[i].id == id) return (int) i;
    return kUnknown;
}

bool Bank::holds(int64_t first, int64_t last, bool experts, std::string& err) const {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "adapters: no current device"; return false; }
    const auto it = cards_.find(device);
    for (size_t a = 0; a < adapters_.size(); ++a)
        for (const Factors& f : adapters_[a].at) {
            const Place& at = places_.list[(size_t) f.place];
            if ((at.experts > 0 && !experts) || (at.layer >= 0 && (at.layer < first || at.layer >= last))) continue;
            const bool there = it != cards_.end() && it->second.table != nullptr;
            const kernels::adapter::Factors row = there ? it->second.rows[a * places_.list.size() + (size_t) f.place] : kernels::adapter::Factors{};
            if (row.rank == f.rank && (row.bias != nullptr) == !f.bias.empty()) continue;
            err = "adapters: CUDA" + std::to_string(device) + " runs " + (at.layer < 0 ? std::string("the embedding or the head") : "layer " + std::to_string(at.layer)) +
                  " without the factors of adapter " + (names_[a].empty() ? "the model starts with" : names_[a]);
            return false;
        }
    return true;
}

const kernels::adapter::Factors* Bank::slots(int place, int device) const {
    const auto it = cards_.find(device);
    if (it == cards_.end() || it->second.table == nullptr) throw std::logic_error("adapters: CUDA" + std::to_string(device) + " holds no factors");
    return it->second.table + place;
}

kernels::adapter::Factors Bank::on_card(int place, int adapter, int device) const {
    (void) slots(place, device);
    const kernels::adapter::Factors row = cards_.at(device).rows[(size_t) adapter * places_.list.size() + (size_t) place];
    if (row.rank == 0) throw std::logic_error("adapters: CUDA" + std::to_string(device) + " lacks the factors of a routed expert's layer");
    return row;
}

const Factors* Bank::host(int place, int adapter) const {
    if (adapter < 0) return nullptr;
    for (const Factors& f : adapters_[(size_t) adapter].at)
        if (f.place == place) return &f;
    return nullptr;
}

}  // namespace basalt::adapter
