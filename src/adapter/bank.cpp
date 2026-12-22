// src/adapter/bank.cpp - see include/basalt/adapter/bank.hpp.
#include "basalt/adapter/bank.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>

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
        for (const Factors& f : a.at) {
            ranks_[(size_t) f.place] = std::max(ranks_[(size_t) f.place], f.rank);
            if (!f.bias.empty()) biased_[(size_t) f.place] = true;
            max_rank_ = std::max(max_rank_, f.rank);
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
    std::vector<kernels::adapter::Factors> rows(adapters_.size() * P);
    uint64_t bytes = 0;
    for (size_t a = 0; a < adapters_.size(); ++a)
        for (const Factors& f : adapters_[a].at) {
            kernels::adapter::Factors& row = rows[a * P + (size_t) f.place];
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
    void* const table = take(rows.size() * sizeof rows[0], rows.data());
    if (table == nullptr) return fail();
    card.table = static_cast<kernels::adapter::Factors*>(table);
    log::info("basalt adapter", "CUDA%d holds %.1f MiB of factors for %zu adapter%s", device, (double) bytes / 1048576.0,
              adapters_.size(), adapters_.size() == 1 ? "" : "s");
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

const kernels::adapter::Factors* Bank::slots(int place, int device) const {
    const auto it = cards_.find(device);
    return it == cards_.end() || it->second.table == nullptr ? nullptr : it->second.table + place;
}

const Factors* Bank::host(int place, int adapter) const {
    if (adapter < 0) return nullptr;
    for (const Factors& f : adapters_[(size_t) adapter].at)
        if (f.place == place) return &f;
    return nullptr;
}

}  // namespace basalt::adapter
