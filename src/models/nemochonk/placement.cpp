#include "placement.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace basalt::models::nemochonk {
namespace {
constexpr auto device = uint8_t(core::ExpertHome::Vram);
constexpr auto host = uint8_t(core::ExpertHome::Ram);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("expert placement: ")+cudaGetErrorString(e));
}
}  // namespace

void Placement::init(int requested, const std::string& profile) {
    slots = requested;
    homes.assign(total,host);
    addresses.resize(total);
    heat_.resize(total);
    last_.resize(2*total);
    routed_.resize(2*total);
    since_map_.resize(total);
    int left = slots;
    if (!profile.empty()) {
        std::vector<std::pair<int32_t,int32_t>> ranked;
        std::string err;
        int64_t count;
        if (!core::read_expert_profile(core::FileRange(profile),moe_layers,expert_count,ranked,count,err))
            throw std::runtime_error(err);
        for (auto [l,e] : ranked) {
            if (!left) break;
            homes[l*expert_count+e] = device;
            --left;
        }
    }
    // Distribute any slots without a prior evenly across the routed layers.
    for (int e = 0; e < expert_count && left; ++e)
        for (int l = 0; l < moe_layers && left; ++l)
            if (auto& h = homes[l*expert_count+e]; h == host) { h = device; --left; }
    check(cudaMemset(counts,0,2*total*sizeof(uint32_t)));
}

void Placement::refresh(cudaStream_t stream) {
    if (!dirty_) return;
    check(cudaMemcpyAsync(routed_.data(),counts,2*total*sizeof(uint32_t),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    // The console reports decode only. Mapped experts are cache misses,
    // computed in place by the same kernel as device-resident experts.
    for (int i = 0; i < total; ++i) {
        const uint32_t delta = routed_[total+i]-last_[total+i];
        last_[total+i] = routed_[total+i];
        since_map_[i] += delta;
        stats.lookups += delta;
        if (homes[i] == device) stats.hits += delta;
    }
    dirty_ = false;
}

void Placement::observe(int rows, bool end, cudaStream_t stream) {
    pending_ += rows;
    dirty_ |= rows > 0;
    if (pending_ < (end ? 16 : 128)) return;
    refresh(stream);
    // A decayed count per (layer, expert). Only move complete blobs between
    // passes, so an already captured graph always reads a coherent table.
    const double retain = std::exp2(-double(pending_)/1024.);
    std::vector<int> cold, hot;
    for (int i = 0; i < total; ++i) {
        const uint32_t delta = routed_[i]-last_[i];
        last_[i] = routed_[i];
        heat_[i] = heat_[i]*retain + delta;
        (homes[i] == device ? hot : cold).push_back(i);
    }
    const int cap = std::min({limit,2*pending_,slots,total-slots});
    pending_ = 0;
    if (frozen || cap == 0) return;
    std::partial_sort(cold.begin(),cold.begin()+cap,cold.end(),[&](int a, int b) {
        return heat_[a] == heat_[b] ? a < b : heat_[a] > heat_[b];
    });
    std::partial_sort(hot.begin(),hot.begin()+cap,hot.end(),[&](int a, int b) {
        return heat_[a] == heat_[b] ? a < b : heat_[a] < heat_[b];
    });
    std::vector<Exchange> pairs;
    pairs.reserve(cap);
    for (int i = 0; i < cap; ++i) {
        const int promote = cold[i], evict = hot[i];
        if (heat_[promote] < 2 || heat_[promote] <= 1.15*heat_[evict]) break;
        pairs.push_back({const_cast<uint8_t*>(addresses[evict]),const_cast<uint8_t*>(addresses[promote])});
        std::swap(addresses[evict],addresses[promote]);
        std::swap(homes[evict],homes[promote]);
    }
    if (pairs.empty()) return;
    check(cudaMemcpyAsync(changes,pairs.data(),pairs.size()*sizeof(Exchange),cudaMemcpyHostToDevice,stream));
    exchange_experts(changes,int(pairs.size()),stream);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(table,addresses.data(),total*sizeof(uint8_t*),cudaMemcpyHostToDevice,stream));
    check(cudaStreamSynchronize(stream));
}

void Placement::map(int64_t& size, std::vector<uint8_t>& cells, std::vector<uint32_t>& hits) {
    size = total;
    core::expert_map_build(homes,since_map_,cells,hits);
    std::fill(since_map_.begin(),since_map_.end(),0);
}
}  // namespace basalt::models::nemochonk
