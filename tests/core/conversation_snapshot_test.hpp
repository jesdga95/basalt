// tests/core/conversation_snapshot_test.hpp - shared fixture and helpers for the conversation
// snapshot test TUs. Each area is its own translation unit; main() lists them in the .cpp.
#pragma once

#include <algorithm>
#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using namespace basalt::core;
using namespace basalt::kernels;

inline int checks = 0;
inline void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
inline void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
struct Fixture {
    ModelGeometry g;
    QsaState state;
    std::vector<void*> device, host;
    std::array<void*,5> sources{};
    std::array<size_t,5> sizes{};

    template<class T> void alloc(T*& p, size_t n, bool pinned = false) {
        if (!n) return;
        void* raw = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&raw, n, cudaHostAllocMapped));
            host.push_back(raw);
            void* mapped = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped, raw, 0));
            p = static_cast<T*>(mapped);
        } else {
            cuda_check(cudaMalloc(&raw, n)); device.push_back(raw); p = static_cast<T*>(raw);
        }
    }
    Fixture(int fmt, int mode) {
        auto& st = state;
        st.kv_mode = mode; st.kv_int8 = fmt==kKvInt8; st.kv_q4 = fmt==kKvQ4; st.kv_fp4 = fmt==kKvQ4; st.kv_hybrid = fmt==3;
        st.kv_k8v5 = fmt==5;
        st.n_pages = 24; st.n_slots = mode ? 4 : st.n_pages;
        st.max_cells = st.n_pages * 4; st.idx_pooled_rows = mode==2 ? 2 : st.max_cells/4+2;
        const size_t per = fmt==kKvQ4 ? kv_q4_bytes_per_head((int)g.head_dim) : g.head_dim*((st.kv_int8 || st.kv_hybrid) ? 1:2);
        const size_t rows = st.max_cells*g.n_head_kv, slot_rows = st.n_slots*4*g.n_head_kv;
        sizes = {rows*per, rows*per, fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0,
                 fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0, (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
        if (fmt==3) {
            sizes = {rows*per, rows*kv_q4_bytes_per_head((int)g.head_dim), rows*(g.head_dim/64)*2, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
            alloc(st.k_q,sizes[0]); alloc(st.v_q4,sizes[1]); alloc(st.k_scale,sizes[2]);
            sources[0]=st.k_q; sources[1]=st.v_q4; sources[2]=st.k_scale;
        } else if (fmt==5) {
            sizes = {rows*kv_k8v5_key_bytes_per_head(g.head_dim), rows*kv_k8v5_value_bytes_per_head(g.head_dim), 0, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
            alloc(st.k_q80,sizes[0]); alloc(st.v_q51,sizes[1]);
            sources[0]=st.k_q80; sources[1]=st.v_q51;
        } else if (fmt==kKvQ4) {
            alloc(st.k_q4,slot_rows*per); alloc(st.v_q4,slot_rows*per);
            if (mode) {alloc(st.host.k_q4,sizes[0],true); alloc(st.host.v_q4,sizes[1],true);}
            sources[0]=mode?st.host.k_q4:st.k_q4; sources[1]=mode?st.host.v_q4:st.v_q4;
        } else if (fmt==kKvInt8) {
            alloc(st.k_q,slot_rows*per); alloc(st.v_q,slot_rows*per);
            alloc(st.k_scale,slot_rows*(g.head_dim/64)*2); alloc(st.v_scale,slot_rows*(g.head_dim/64)*2);
            if (mode) {
                alloc(st.host.k_q,sizes[0],true); alloc(st.host.v_q,sizes[1],true);
                alloc(st.host.k_scale,sizes[2],true); alloc(st.host.v_scale,sizes[3],true);
            }
            sources[0]=mode?st.host.k_q:st.k_q; sources[1]=mode?st.host.v_q:st.v_q;
            sources[2]=mode?st.host.k_scale:st.k_scale; sources[3]=mode?st.host.v_scale:st.v_scale;
        } else {
            alloc(st.k_pool,slot_rows*per); alloc(st.v_pool,slot_rows*per);
            if (mode) {alloc(st.host.k_pool,sizes[0],true); alloc(st.host.v_pool,sizes[1],true);}
            sources[0]=mode?st.host.k_pool:st.k_pool; sources[1]=mode?st.host.v_pool:st.v_pool;
        }
        alloc(st.idx_pooled,sizes[4]); st.idx_pooled_stride=g.idx_key_dim; sources[4]=st.idx_pooled;
        alloc(st.page_table,st.n_pages*4);
        if (mode==1) {
            auto& m=st.map;
            m.page_table=st.page_table; m.n_blocks=st.n_pages; m.n_slots=st.n_slots;
            alloc(m.slot_block,st.n_slots*4); alloc(m.slot_stamp,st.n_slots*4); alloc(m.slot_ref,st.n_slots*4);
            alloc(m.miss_block,st.n_slots*4); alloc(m.miss_slot,st.n_slots*4); alloc(m.ctl,kKvCtlInts*4);
        } else if (mode==2) {
            kv_ring_table(st.page_table,st.n_pages,st.n_slots,nullptr);
        }
    }
    void fill(uint8_t salt) {
        for (size_t i=0;i<sources.size();++i) {
            std::vector<uint8_t> data(sizes[i]);
            for (size_t j=0;j<data.size();++j) data[j]=(uint8_t)(salt+i*31+j*7+j/257);
            if (!data.empty()) cuda_check(cudaMemcpy(sources[i],data.data(),data.size(),cudaMemcpyDefault));
        }
    }
    void fill_after(uint8_t salt, int64_t first_dirty) {
        for (size_t i=0;i<sources.size();++i) {
            const size_t offset = i == 4 ? size_t(first_dirty/4)*g.idx_key_dim*4
                                         : (sizes[i]/size_t(state.max_cells))*size_t((first_dirty/4)*4);
            if (sizes[i] > offset)
                cuda_check(cudaMemset(static_cast<uint8_t*>(sources[i])+offset, salt, sizes[i]-offset));
        }
    }
    ~Fixture() { for (void* p:device) cudaFree(p); for (void* p:host) cudaFreeHost(p); }
};
inline bool equal(const ConversationKv& a,const ConversationKv& b) {
    return a.k==b.k && a.v==b.v && a.k_scale==b.k_scale && a.v_scale==b.v_scale && a.pooled==b.pooled;
}

// every file of a directory, by name; the directory is removed
inline std::map<std::string, std::vector<uint8_t>> take_dir(const std::string& dir) {
    std::map<std::string, std::vector<uint8_t>> out;
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir, files)) return out;
    for (const auto& f : files) {
        std::vector<uint8_t>& b = out[f.name];
        b.resize((size_t) f.bytes);
        std::FILE* fp = basalt::platform::open_file_utf8(dir + "/" + f.name, "rb");
        if (!fp || std::fread(b.data(), 1, b.size(), fp) != b.size()) b.clear();
        if (fp) std::fclose(fp);
        basalt::platform::remove_file(dir + "/" + f.name);
    }
    basalt::platform::remove_file(dir);
    return out;
}

// K/V layers held in RAM given to a sink as a disk read would: pieces that end mid-page
class ImageKvRead final : public ConversationKvRead {
public:
    explicit ImageKvRead(const std::vector<ConversationKv>& kv) : kv_(kv) {}
    size_t layers() const override { return kv_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return buffer(layer, part).size(); }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        std::vector<uint8_t> piece;
        for (size_t j = 0; j < kv_.size(); ++j)
            for (int i = 0; i < 5; ++i) {
                const ConversationBuffer& b = buffer(j, i);
                for (uint64_t o = 0, step = 65543; o < b.size(); o += step) {
                    const uint64_t n = std::min<uint64_t>(step, b.size() - o);
                    piece.resize(n);
                    if (!b.read(piece.data(), o, n) || !sink(j, i, o, piece.data(), n)) {
                        error = "a piece was not taken";
                        return false;
                    }
                }
            }
        return true;
    }

private:
    const ConversationBuffer& buffer(size_t j, int i) const {
        const ConversationKv& k = kv_[j];
        return i == 0 ? k.k : i == 1 ? k.v : i == 2 ? k.k_scale : i == 3 ? k.v_scale : k.pooled;
    }
    const std::vector<ConversationKv>& kv_;
};
