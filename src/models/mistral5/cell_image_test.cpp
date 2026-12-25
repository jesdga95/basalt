// A cut of a parked split cache must restore the same cells as a save at the shorter position.
#include "models/mistral5/cell_image.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/kv_stage.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace {
using namespace basalt::models::mistral5;
using namespace basalt::core;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void gpu(cudaError_t e) { check(e == cudaSuccess, cudaGetErrorString(e)); }

constexpr int kPositions = 9216;
constexpr int cuts[] = {127, 128, 129, 2175, 2176, 2177, 4096};

struct Cache {
    std::vector<SdsaCache> layers;
    SdsaCache draft;
    std::vector<uint8_t*> pages;
    uint8_t *index = nullptr, *prefix = nullptr;
    int resident;
    int64_t index_cs, kv_cs;

    Cache(bool mtp, int split)
        : layers(8), resident(split), index_cs((8 + mtp) * 144),
          kv_cs(8 * kv_row_bytes(KvFmt::Fp8) + (mtp ? kv_row_bytes(KvFmt::Bf16) : 0)) {
        gpu(cudaMalloc(&index, kPositions * index_cs));
        gpu(cudaMalloc(&prefix, resident * kv_cs));
        for (int pos = resident; pos < kPositions; pos += kKvPage) {
            uint8_t* page = nullptr;
            gpu(cudaHostAlloc(&page, kKvPage * kv_cs, cudaHostAllocMapped));
            pages.push_back(page);
        }
        for (size_t i = 0; i < layers.size() + mtp; ++i) {
            auto& c = i == layers.size() ? draft : layers[i];
            c.fmt = i == layers.size() ? KvFmt::Bf16 : KvFmt::Fp8;
            c.cs = kv_cs;
            c.idx_cs = index_cs;
            c.kv = prefix + i * kv_row_bytes(KvFmt::Fp8);
            c.resident = resident;
            c.pages = pages.data();
        }
    }
    ~Cache() {
        cudaFree(index);
        cudaFree(prefix);
        for (auto* p : pages) cudaFreeHost(p);
    }
    CellImage image() const { return {index, index_cs + kv_cs, layers, draft, pages}; }

    void fill(bool clear) {
        const auto bytes = [&](uint8_t* p, size_t n, size_t seed) {
            for (size_t i = 0; i < n; ++i) p[i] = clear ? 0 : (uint8_t) ((i + i / 251 + seed) % 251 + 1);
        };
        std::vector<uint8_t> tmp(kPositions * index_cs);
        bytes(tmp.data(), tmp.size(), 17);
        gpu(cudaMemcpy(index, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
        bytes(tmp.data(), resident * kv_cs, 29);
        gpu(cudaMemcpy(prefix, tmp.data(), resident * kv_cs, cudaMemcpyHostToDevice));
        for (size_t j = 0; j < pages.size(); ++j) bytes(pages[j], kKvPage * kv_cs, 43 + j);
    }
};

std::vector<ConversationKv> save(const CellImage& image, int n) {
    std::vector<ConversationKv> kv;
    image.allocate(kv, n);
    check(image.transfer(kv, n), "capture");
    return kv;
}

void sizing() {
    Geometry g;
    g.blocks.assign(8, Block{0, 0, Kind::Sdsa});
    basalt::model::LoadRequest req{};
    constexpr int64_t context = 65536;
    const auto plan = [&](int n, bool mtp = true) {
        req.kv_resident = n;
        return size_start(g, KvFmt::Fp8, mtp, mtp ? 1 : 0, context, req, {}, 0);
    };
    const Sizing full = plan(0), split = plan(8192);
    check(full.pool == plan(context).pool && full.host_tail == 0 && full.stage == 0, "resident plan");
    check(full.pool - split.pool == (context - 8192) * 5248 && split.kv_per_token == 1296 && !split.lendable,
          "streamed card plan");
    check(split.stage == (context - 8192) * 528 && split.host_tail == (context - 8192) * 5248, "streamed tail");
    check(plan(context - 1, false).host_tail == kKvPage * 4224, "last partial page without MTP");
    req.sessions = 4;
    check(plan(16384).pool == plan(0).pool && plan(16384).host_tail == (context - 16384) * 5248,
          "one full slot still needs a tail when all prefixes fill the pool");
    check(plan(63).host_tail == 35ull * kKvPage * 5248, "separate partial pages");
}

void staging() {
    Cache src(true, 63);
    src.fill(false);
    const size_t row = kv_row_bytes(KvFmt::Fp8), offset = 7 * kKvPage * row;
    std::vector<uint8_t*> pages;
    for (auto* page : src.pages) {
        uint8_t* dev = nullptr;
        gpu(cudaHostGetDevicePointer((void**) &dev, page, 0));
        pages.push_back(dev);
    }
    // Start and end inside pages and cross more than one boundary. Poison the old source after staging.
    constexpr int first = kKvPage - 63, end = 3 * kKvPage + 17;
    std::vector<uint8_t> expected(end * row), got(end * row);
    for (int i = 0; i < end; ++i)
        std::memcpy(expected.data() + i * row, src.pages[i / kKvPage] + offset + (i % kKvPage) * row, row);
    uint8_t* dst = nullptr;
    gpu(cudaMalloc(&dst, got.size()));
    stage_kv_rows(dst, pages, offset, row, 0, first, nullptr);
    gpu(cudaDeviceSynchronize());
    std::memset(src.pages.front() + offset, 0, first * row);
    stage_kv_rows(dst, pages, offset, row, first, end, nullptr);
    gpu(cudaMemcpy(got.data(), dst, got.size(), cudaMemcpyDeviceToHost));
    gpu(cudaFree(dst));
    check(got == expected, "incremental mapped page staging");
}

void resident_image() {
    Cache src(false, 128);
    src.fill(false);
    // The original resident layout is a single interleaved device range.
    const std::vector<SdsaCache> layers(8);
    const SdsaCache draft{};
    const std::vector<uint8_t*> pages;
    const CellImage image{src.index, src.index_cs, layers, draft, pages};
    const auto kv = save(image, 4096);
    check(kv.size() == 1 && kv.front().format == 0x4d35 && image.matches(kv, 4096), "resident format");
    const auto expected = kv.front().k;
    gpu(cudaMemset(src.index, 0, 4096 * src.index_cs));
    check(image.transfer(kv, 4096) && save(image, 4096).front().k == expected && kv.front().k == expected, "resident restore");
}

void test(bool mtp) {
    // With a drafter, also move the split across the restored rows.
    Cache src(mtp, 128), dst(mtp, mtp ? 257 : 128);
    src.fill(false);
    const auto path = std::filesystem::temp_directory_path() /
                      ("basalt-mistral5-cells-" + std::to_string(basalt::platform::process_id()) + (mtp ? "-mtp" : "-solo"));
    check(std::filesystem::create_directory(path), "temporary directory");
    const auto utf8 = path.u8string();
    const std::string dir(utf8.begin(), utf8.end());
    std::string err;
    std::vector<int32_t> ids(kPositions);
    std::iota(ids.begin(), ids.end(), 1);
    {
        ConversationStore store;
        if (!store.open(dir, 42, 1ull << 30, err)) throw std::runtime_error(err);
        SavedConversation s;
        s.layer_hi = 8;
        s.live.ids = ids;
        s.live.state_a.resize(64);
        for (int n : cuts) {
            auto& cp = s.checkpoints.emplace_back();
            cp.ids.assign(ids.begin(), ids.begin() + n);
            cp.state_a.resize(64);
        }
        s.kv = save(src.image(), kPositions);
        check(store.put(std::move(s), 1ull << 30), "queue image");
        store.flush();
        check(store.stats().written == 1, "write image");
    }
    {
        ConversationStore store;
        if (!store.open(dir, 42, 1ull << 30, err)) throw std::runtime_error(err);
        const auto restore = [&](int n) {
            std::vector<int32_t> branch(ids.begin(), ids.begin() + n);
            branch.push_back(-1);
            const auto match = store.best(branch.data(), branch.size(), {}, 0);
            check(match.tokens == n, "match checkpoint");
            SavedConversation got;
            if (!store.load(match, got, err)) throw std::runtime_error(err);
            const auto& kv = got.kv;
            dst.fill(true);
            const auto image = dst.image();
            check(image.matches(kv, n) && image.transfer(kv, n), "restore");
            const auto want = save(src.image(), n), actual = save(image, n);
            for (size_t i = 0; i < want.size(); ++i)
                check(want[i].k == actual[i].k, "restored bytes differ from a direct save");
            got.kv.front().format = 0x4d36;
            check(!image.matches(kv, n), "accepted the old split format");
            got.kv.front().format = image.format();
            got.kv.back().k.pop_back();
            check(!image.matches(kv, n), "accepted a truncated layer");
        };
        for (int n : cuts) restore(n);
        restore(kPositions);
    }
    std::filesystem::remove_all(path);
}

}  // namespace

int main() {
    try {
        sizing();
        staging();
        resident_image();
        test(false);
        test(true);
    } catch (const std::exception& e) {
        std::printf("mistral5_cell_image_test: %s\n", e.what());
        return 1;
    }
    std::puts("mistral5_cell_image_test: all passed");
    return 0;
}
