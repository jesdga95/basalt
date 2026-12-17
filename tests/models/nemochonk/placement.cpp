#include "models/nemochonk/placement.hpp"
#include "models/nemochonk/experts.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace basalt::models::nemochonk;
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok) {
    if (!ok) throw std::runtime_error("expert placement mismatch");
}

void run() {
    Placement p;
    constexpr int n = Placement::total;
    constexpr int chosen = n-1;
    constexpr int bytes = kExpertBytes;
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaMalloc(&p.table,n*sizeof(uint8_t*)));
    check(cudaMalloc(&p.counts,2*n*sizeof(uint32_t)));
    check(cudaMalloc(&p.changes,Placement::limit*sizeof(Exchange)));
    p.init(1,"");
    uint8_t *gpu, *ram, *alias;
    check(cudaMalloc(&gpu,bytes));
    check(cudaHostAlloc(&ram,bytes,cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&alias,ram,0));
    std::vector<uint8_t> a(bytes), b(bytes), got(bytes);
    std::mt19937 rng(55);
    for (int i = 0; i < bytes; ++i) { a[i] = uint8_t(rng()); b[i] = uint8_t(rng()); }
    std::copy(b.begin(),b.end(),ram);
    check(cudaMemcpy(gpu,a.data(),bytes,cudaMemcpyHostToDevice));
    p.addresses[0] = gpu;
    p.addresses[chosen] = alias;
    std::vector<uint32_t> counts(2*n);
    auto step = [&]() {
        check(cudaMemcpyAsync(p.counts,counts.data(),2*n*sizeof(uint32_t),cudaMemcpyHostToDevice,stream));
        p.observe(128,false,stream);
    };
    auto verify = [&](int id, const auto& on_device, const auto& mapped) {
        const uint8_t* installed = nullptr;
        check(cudaMemcpy(&installed,p.table+id,sizeof(installed),cudaMemcpyDeviceToHost));
        require(installed == gpu && p.addresses[id] == gpu && p.homes[id] == 0);
        check(cudaMemcpy(got.data(),gpu,bytes,cudaMemcpyDeviceToHost));
        require(on_device == got && std::equal(mapped.begin(),mapped.end(),ram));
    };
    counts[chosen] = 45;
    counts[n+chosen] = 5;
    step();
    verify(chosen,b,a);
    require(p.stats.lookups == 5 && p.stats.hits == 0);
    counts[n+chosen] += 3;
    counts[chosen] += 3;
    counts[0] = 100;
    p.frozen = true;
    step();
    verify(chosen,b,a);
    require(p.stats.lookups == 8 && p.stats.hits == 3);
    p.frozen = false;
    step();
    verify(0,a,b);
    int64_t size;
    std::vector<uint8_t> homes;
    std::vector<uint32_t> routed;
    p.map(size,homes,routed);
    require(size == n && std::accumulate(routed.begin(),routed.end(),0) == 8);
    p.map(size,homes,routed);
    require(std::accumulate(routed.begin(),routed.end(),0) == 0);
    check(cudaFree(gpu));
    check(cudaFreeHost(ram));
    check(cudaFree(p.table));
    check(cudaFree(p.counts));
    check(cudaFree(p.changes));
    check(cudaStreamDestroy(stream));
}
}  // namespace

int main() try {
    run();
    std::puts("PASS: MXFP4 promotion, freeze, eviction, address table, statistics and map");
    return 0;
} catch (const std::exception& e) {
    std::printf("FAIL: %s\n",e.what());
    return 1;
}
