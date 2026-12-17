// Native half of mtp_parity.py. Load only the draft tensors and experts
// reached by the reference, with a compact embedding table for the probe.
#include "models/nemochonk/mtp.hpp"
#include "models/nemochonk/attention.hpp"
#include "models/nemochonk/experts.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace basalt::models::nemochonk;
namespace fs = std::filesystem;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T>
std::vector<T> load(const fs::path& path, size_t count) {
    std::vector<T> data(count);
    std::ifstream f(path,std::ios::binary);
    if (fs::file_size(path) != count*sizeof(T) ||
        !f.read(reinterpret_cast<char*>(data.data()),count*sizeof(T)))
        throw std::runtime_error("invalid fixture: " + path.string());
    return data;
}

template<class T>
std::vector<T> readback(const T* p, size_t n) {
    std::vector<T> result(n);
    check(cudaMemcpy(result.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
    return result;
}

template<class T>
void write(const fs::path& path, const std::vector<T>& data) {
    std::ofstream f(path,std::ios::binary);
    if (!f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T)))
        throw std::runtime_error("fixture output failed");
}

struct Source {
    fs::path dir;
    std::vector<void*> owned;
    ~Source() { for (void* p : owned) cudaFree(p); }
    template<class T> T* take(size_t n) {
        T* p = nullptr;
        check(cudaMalloc(&p,n*sizeof(T)));
        owned.push_back(p);
        return p;
    }
    template<class T> T* copy(const std::vector<T>& data) {
        auto* p = take<T>(data.size());
        check(cudaMemcpy(p,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    Matrix mat(const std::string& k, int rows, int cols) {
        return copy(load<uint16_t>(dir/k,rows*cols));
    }
    Vector vec(const std::string& k, int n) { return copy(load<float>(dir/k,n)); }
    Vector bias(const std::string& k) { return vec(k,expert_count); }
};

void run(const fs::path& dir, int n) {
    if (n < 2 || n > 16) throw std::invalid_argument("expected 2..16 MTP pairs");
    Source src{dir,{}};
    auto m = bind_mtp(src);
    const auto ids = load<int>(dir/"ids",n*kExpertTopK);
    auto* empty = src.take<uint8_t>(kExpertBytes);
    check(cudaMemset(empty,0,kExpertBytes));
    std::vector<const uint8_t*> table(expert_count,empty);
    for (int id : ids) {
        auto& p = table.at(id);
        if (p == empty) p = src.copy(load<uint8_t>(dir/std::to_string(id),kExpertBytes));
    }
    m.block.table = src.copy(table);
    const auto* embedding = src.mat("embedding",n,width);
    const auto* embeds = src.vec("embeds",n*width);
    const auto* h = src.vec("hidden",n*width);
    std::vector<int> rows(n);
    std::iota(rows.begin(),rows.end(),0);
    const auto* pos = src.copy(rows);
    std::reverse(rows.begin(),rows.end());
    const auto* tokens = src.copy(rows);
    constexpr int capacity = 2049;
    auto* kv = src.take<uint16_t>(capacity*640);
    auto* w = src.take<Work>(1);
    auto* scratch = src.take<uint8_t>(attention_scratch_bytes(capacity));
    auto* result = src.take<float>(n*width);
    auto* routes = src.take<int>(n*kExpertTopK);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    mtp_cache(m,embedding,tokens,h,pos,kv,w,n,stream);
    check(cudaStreamSynchronize(stream));
    const auto expected = readback(kv,n*640);
    write(dir/"cache",expected);
    write(dir/"pair",readback(w->hidden,n*2*width));
    check(cudaMemsetAsync(kv,0,n*640*sizeof(uint16_t),stream));
    mtp_cache(m,nullptr,nullptr,h,pos,kv,w,n,stream,embeds);
    check(cudaStreamSynchronize(stream));
    if (expected != readback(kv,n*640)) throw std::runtime_error("embedding override changed cache");

    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    mtp_step(m,embedding,w->input.tokens,w->x,w->pos,kv,w,w->x,scratch,capacity,2048,stream);
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&exec,graph,0));
    // Poison each predicted row, then replace it with its target pair.
    // Later positions already exist and must remain invisible.
    for (int r = n-1; r >= 0; --r) {
        check(cudaMemsetAsync(kv+r*640,0xff,640*sizeof(uint16_t),stream));
        check(cudaMemcpyAsync(w->x,h+r*width,width*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        check(cudaMemcpyAsync(w->pos,pos+r,sizeof(int),cudaMemcpyDeviceToDevice,stream));
        check(cudaMemcpyAsync(w->input.tokens,tokens+r,sizeof(int),cudaMemcpyDeviceToDevice,stream));
        check(cudaGraphLaunch(exec,stream));
        check(cudaMemcpyAsync(result+r*width,w->x,width*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        check(cudaMemcpyAsync(routes+r*kExpertTopK,w->ids,kExpertTopK*sizeof(int),cudaMemcpyDeviceToDevice,stream));
    }
    check(cudaStreamSynchronize(stream));
    if (expected != readback(kv,n*640)) throw std::runtime_error("prefill and draft cache disagree");
    if (ids != readback(routes,n*kExpertTopK)) throw std::runtime_error("MTP expert selection mismatch");
    const auto output = readback(result,n*width);
    write(dir/"output",output);

    // Repeat the first pair to cross the sparse boundary: all selected
    // values equal the original single-position value.
    std::vector<uint16_t> repeated(2048*640);
    for (int r = 0; r < 2048; ++r) std::copy_n(expected.data(),640,repeated.data()+r*640);
    const int last = 2048;
    check(cudaMemcpyAsync(kv,repeated.data(),repeated.size()*sizeof(uint16_t),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(w->pos,&last,sizeof(int),cudaMemcpyHostToDevice,stream));
    mtp_step(m,embedding,tokens,h,w->pos,kv,w,w->x,scratch,capacity,capacity,stream);
    check(cudaStreamSynchronize(stream));
    const auto sparse = readback(w->x,width);
    for (int i = 0; i < width; ++i)
        if (!(std::abs(output[i]-sparse[i]) < 1.e-4f)) throw std::runtime_error("sparse MTP mismatch");
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    std::puts("MTP prefill, embeddings, graph overwrite, routing and sparse check passed");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("use mtp_parity.py to generate the reference fixture");
        run(argv[1],std::stoi(argv[2]));
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n",e.what());
        return 1;
    }
}
