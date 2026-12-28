// Exercise the real tier allocator over the host CUDA stubs and actual disk I/O.
#include "models/mistral5/cold_kv.hpp"

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
constexpr uint64_t MiB = 1ull << 20;
constexpr int row_bytes = int(kv_row_bytes(KvFmt::Fp8));
constexpr int page_bytes = 20480;   // 528 bytes times 32 rows, rounded to a 4 KiB sector

void expect(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void test_hot_and_prefill() {
    ColdKvPool pool({row_bytes}, 2048, 1024, 16 * MiB, page_bytes * 2, page_bytes * 8, nullptr);
    ColdKvLayer layer(pool, pool.new_slot(), 0, KvFmt::Fp8, 1024);
    const auto table = layer.device_table();
    expect(cuda_stub::in_device(table, 32 * sizeof(uint8_t*)), "page table resides on device");
    layer.prepare_write(0, 64, nullptr);
    expect(cuda_stub::in_device(table[0], row_bytes) && cuda_stub::in_device(table[1], row_bytes), "hot pages on device");
    table[0][0] = 17;
    layer.prepare_write(64, 1, nullptr);
    expect(!cuda_stub::in_device(table[0], row_bytes) && table[0][0] == 17, "LRU demotion preserves contents");
    uint8_t* loan = nullptr;
    expect(cudaMalloc(&loan, page_bytes) == cudaSuccess, "create simulated expert loan");
    pool.begin_prefill(page_bytes * 2, loan, page_bytes);
    layer.prepare_write(96, 96, nullptr);
    for (int i = 3; i < 6; ++i) {
        expect(cuda_stub::in_device(table[i], row_bytes), "prefill consumes borrowed pages");
        table[i][0] = uint8_t(i + 20);
    }
    expect(table[3] == loan, "prefill uses the unused expert loan first");
    layer.prepare_write(192, 1, nullptr);
    expect(!cuda_stub::in_device(table[6], row_bytes), "prefill respects available budget");
    pool.end_prefill(nullptr);
    for (int i = 3; i < 6; ++i)
        expect(!cuda_stub::in_device(table[i], row_bytes) && table[i][0] == i + 20, "flush frees borrowed pages");
    expect(cuda_stub::in_device(table[1], row_bytes) && cuda_stub::in_device(table[2], row_bytes), "hot pages survive flush");
    expect(layer.device_table() == table, "page table address stable");
    pool.end_prefill(nullptr);
    expect(cuda_stub::in_device(loan, page_bytes), "expert loan remains owned by the expert tier");
    cudaFree(loan);
    expect(cuda_stub::state().used == uint64_t(2 * page_bytes) + 32 * sizeof(uint8_t*), "only decode slabs and the page table remain");
}

void test_prefill_slab_sizes() {
    constexpr int pages = 2050;
    constexpr int context = pages * kSdsaPageTokens;
    constexpr uint64_t bytes = uint64_t(pages) * page_bytes;
    ColdKvPool pool({row_bytes}, 2048, context, bytes, 0, bytes, nullptr);
    ColdKvLayer layer(pool, pool.new_slot(), 0, KvFmt::Fp8, context);
    const auto live_before = cuda_stub::state().live.size();
    pool.begin_prefill(bytes);
    layer.prepare_write(0, context, nullptr);
    expect(cuda_stub::state().live.size() - live_before == 3, "2050 pages require three VRAM slabs");
    pool.end_prefill(nullptr);
    expect(cuda_stub::state().live.size() == live_before, "device table survives while prefill slabs are released");

    uint8_t* loan = nullptr;
    expect(cudaMalloc(&loan, bytes) == cudaSuccess, "create large simulated expert loan");
    ColdKvLayer borrowed(pool, pool.new_slot(), 0, KvFmt::Fp8, context);
    const auto before_borrow = cuda_stub::state().live.size();
    pool.begin_prefill(0, loan, bytes);
    borrowed.prepare_write(0, context, nullptr);
    expect(cuda_stub::state().live.size() == before_borrow, "borrowing requires no additional CUDA allocations");
    expect(borrowed.device_table()[0] == loan, "table points to the borrowed VRAM");
    layer.trim(0);
    pool.end_prefill(nullptr);
    cudaFree(loan);
}

void test_empty_prefill_reserve(bool enabled) {
    constexpr int context = 1 << 20;
    constexpr uint64_t prefill = 1024 * MiB;
    constexpr uint64_t hot = 128 * MiB;
    std::vector<uint32_t> layer_rows(9, row_bytes);
    layer_rows.push_back(uint32_t(kv_row_bytes(KvFmt::Bf16)));
    ColdKvPool pool(layer_rows, 2048, context, 6144 * MiB, hot, prefill, nullptr);
    const auto slot = pool.new_slot();
    ColdKvLayer layer(pool, slot, 0, KvFmt::Fp8, context);
    expect(pool.prefill_stage_reserve() == 0, "empty session has no resident RAM pages");
    expect(pool.prefill_stage_reserve(16 * 1024) == 0, "small cold prompt fits in VRAM");
    expect(pool.prefill_stage_reserve(340 * 1024) == (enabled ? 340 * MiB : 0),
           "340K cold prompt reserves a complete largest layer");
    expect(pool.prefill_stage_reserve(512 * 1024) == (enabled ? 512 * MiB : 0),
           "512K cold prompt reserves a complete largest layer");
    expect(pool.prefill_stage_reserve(context) == (enabled ? prefill / 2 : 0),
           "oversized cold prompt leaves half the budget for writes");
}

void test_ram_prefill_staging(bool enabled) {
    constexpr int context = 256;
    ColdKvPool pool({row_bytes, row_bytes}, 2048, context, 16 * MiB, 0, 6 * page_bytes, nullptr);
    const auto slot = pool.new_slot();
    ColdKvLayer first(pool, slot, 0, KvFmt::Fp8, context);
    ColdKvLayer second(pool, slot, 1, KvFmt::Fp8, context);
    const auto table = first.device_table();
    const auto other = second.device_table();
    first.prepare_write(64, 1, nullptr);
    second.prepare_write(0, 1, nullptr);  // a gap between the first layer's physical pages
    first.prepare_write(0, 64, nullptr);
    const auto left = table[0], right = table[1], excess = table[2], next = other[0];
    *left = 15;
    *right = 29;
    *excess = 43;
    *next = 57;
    const uint64_t requested = pool.prefill_stage_reserve();
    expect(requested == (enabled ? 3 * page_bytes : 0), "reserve the largest RAM layer when enabled");

    uint8_t* loan = nullptr;
    expect(cudaMalloc(&loan, 2 * page_bytes) == cudaSuccess, "allocate shared prompt loan");
    const auto used = cuda_stub::state().used;
    const auto capacity = cuda_stub::state().total;
    cuda_stub::state().total = used;  // larger external block cannot be allocated
    pool.begin_prefill(3 * page_bytes, loan, 2 * page_bytes, requested);
    cuda_stub::state().total = capacity;
    const auto copies = cuda_stub::state().h2d_calls;
    cuda_stub::state().defer_h2d = true;
    first.stage_ram_for_prefill(nullptr);
    expect(!first.all_in_vram(), "partial staging leaves a mapped page");
    expect(table[0] == left, "asynchronous table update has not been consumed");
    first.unstage_ram_for_prefill(nullptr);
    if (enabled) {
        expect(table[0] == loan && table[1] == loan + page_bytes && table[2] == excess,
               "event consumes the staged table before its pinned upload is reused");
        expect(*table[0] == 15 && *table[1] == 29 && *table[2] == 43, "staging preserves data and falls back to mapped RAM");
    }
    expect(cuda_stub::state().h2d_calls - copies == (enabled ? 3u : 0u),
           "adjacent pages use one data copy and two table copies when enabled");
    cudaStreamSynchronize(nullptr);
    cuda_stub::state().defer_h2d = false;
    expect(table[0] == left && table[1] == right && table[2] == excess, "unstage restores the original addresses");

    second.stage_ram_for_prefill(nullptr);
    expect(second.all_in_vram() == enabled, "fully staged layer can use the TC path");
    expect(other[0] == (enabled ? loan : next) && *other[0] == 57, "the next layer reuses the same workspace");
    second.unstage_ram_for_prefill(nullptr);
    pool.end_prefill(nullptr);
    expect(other[0] == next && cuda_stub::state().used == used, "end prefill hands back the loan");
    cudaFree(loan);

    pool.begin_prefill(4 * page_bytes, nullptr, 0, requested);
    const auto split_copies = cuda_stub::state().h2d_calls;
    first.stage_ram_for_prefill(nullptr);
    expect(first.all_in_vram() == enabled, "stage flag controls mapped-page residency");
    expect(cuda_stub::state().h2d_calls - split_copies == (enabled ? 3u : 0u),
           "a gap splits the copy without including another layer, followed by one table upload");
    expect(cuda_stub::state().used == used - 2 * page_bytes + requested, "owned workspace is capped by the prefill limit");
    expect(*table[0] == 15 && *table[1] == 29 && *table[2] == 43, "all staged pages preserve their contents");
    first.unstage_ram_for_prefill(nullptr);
    expect(!first.all_in_vram(), "unstaging restores mapped-page residency");
    pool.end_prefill(nullptr);
    expect(cuda_stub::state().used == used - 2 * page_bytes && table[0] == left, "owned workspace is freed");
}

void test_long_restore(int pages_per_layer) {
    constexpr int tokens = kSdsaPageTokens;
    const int context = pages_per_layer * tokens;
    const uint64_t ram = uint64_t(4 * pages_per_layer) * page_bytes;
    ColdKvPool pool({row_bytes, row_bytes}, 16, context, ram, 2 * page_bytes, 2 * page_bytes, nullptr);
    const auto first = pool.new_slot(), second = pool.new_slot();
    ColdKvLayer a(pool, first, 0, KvFmt::Fp8, context), b(pool, first, 1, KvFmt::Fp8, context);
    ColdKvLayer c(pool, second, 0, KvFmt::Fp8, context), d(pool, second, 1, KvFmt::Fp8, context);
    a.prepare_write(0, 2 * tokens, nullptr);
    pool.begin_prefill(2 * page_bytes);
    b.prepare_write(0, 2 * tokens, nullptr);
    expect(cuda_stub::in_device(a.device_table()[0], page_bytes) &&
           cuda_stub::in_device(b.device_table()[0], page_bytes), "start with Hot and Prefill pages");
    std::fill_n(a.device_table()[0], row_bytes * tokens, uint8_t{43});
    std::fill_n(a.device_table()[1], row_bytes * tokens, uint8_t{54});
    std::vector<uint8_t> packed(3 * row_bytes, 0xee);
    auto& stub = cuda_stub::state();
    const auto snapshot_syncs = stub.stream_syncs;
    stub.defer_d2h = true;
    a.snapshot_page(0, packed.data(), 2, false, nullptr);
    a.snapshot_page(1, packed.data() + 2 * row_bytes, 1, false, nullptr);
    expect(stub.stream_syncs == snapshot_syncs && packed[0] == 0xee && packed.back() == 0xee,
           "Hot snapshots queue copies without synchronizing");
    cudaStreamSynchronize(nullptr);
    stub.defer_d2h = false;
    expect(packed[0] == 43 && packed[row_bytes] == 43 && packed[2 * row_bytes] == 54,
           "one fence completes both snapshots, including the partial page");

    std::vector<uint8_t> data(row_bytes * tokens, 0xff);
    auto restore_slot = [&](ColdKvLayer& x, ColdKvLayer& y, int slot) {
        const auto uploads = stub.h2d_calls, downloads = stub.d2h_calls, syncs = stub.stream_syncs;
        const auto start = std::chrono::steady_clock::now();
        for (int p = 0; p < pages_per_layer; ++p) {
            data[0] = uint8_t(p % 251 + 1);
            const int rows = p + 1 == pages_per_layer ? 1 : tokens;
            x.restore_page_ram(p, data.data(), rows);
            y.restore_page_ram(p, data.data(), rows);
        }
        expect(stub.h2d_calls == uploads && stub.d2h_calls == downloads && stub.stream_syncs == syncs,
               "restoring has no per-page DMA, synchronization or table upload");
        pool.publish_tables(nullptr);
        expect(stub.h2d_calls - uploads == 2, "one table upload per changed layer");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cout << "restore " << 2 * pages_per_layer << " pages, slot " << slot << ": " << ms << " ms\n";
        for (const auto* layer : {&x, &y}) {
            const auto table = layer->device_table();
            for (int p = 0; p < pages_per_layer; ++p)
                expect(table[p] && table[p][0] == p % 251 + 1 && !cuda_stub::in_device(table[p], page_bytes),
                       "every restored page contains the right bytes in RAM");
            expect(table[pages_per_layer - 1][row_bytes] == 0 && table[pages_per_layer - 1][page_bytes - 1] == 0,
                   "partial page has a zeroed tail and padding");
        }
    };
    restore_slot(a, b, 1);
    pool.end_prefill(nullptr);
    restore_slot(c, d, 2);
    auto* original = a.device_table()[0];
    a.restore_page_ram(0, data.data(), 1);
    a.trim(tokens);
    pool.publish_tables(nullptr);
    expect(a.device_table()[0] == original && original[row_bytes] == 0 &&
           !a.device_table()[1] && !a.device_table()[pages_per_layer - 1] && d.device_table()[1],
           "reuse RAM, clear overwritten tails and publish trim without touching the other slot");

    // Many older RAM pages must not affect selection from the Hot list.
    a.prepare_write(tokens, 2 * tokens, nullptr);
    a.device_table()[1][0] = 73;
    a.prepare_write(3 * tokens, tokens, nullptr);
    expect(!cuda_stub::in_device(a.device_table()[1], page_bytes) && a.device_table()[1][0] == 73 &&
           cuda_stub::in_device(a.device_table()[3], page_bytes), "Hot LRU victim demotes with bytes intact");
}

void test_disk() {
    const auto utf8 = std::filesystem::current_path().u8string();
    const std::string path(utf8.begin(), utf8.end());
    ColdKvPool small({row_bytes, uint32_t(kv_row_bytes(KvFmt::Bf16))}, 2048, 4096, 16 * MiB, 0, 0, path.c_str());
    bool rejected = false;
    try {
        ColdKvPool too_small({row_bytes, uint32_t(kv_row_bytes(KvFmt::Bf16))}, 2048, 32768, 16 * MiB, 0, 0, path.c_str());
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()).find("at least 33 MiB") != std::string::npos;
    }
    expect(rejected, "reports the geometry-dependent NVMe minimum");
    // Reserve staging for sixteen unique pages, and just 38 RAM pages to
    // force batched eviction. The pool later reuses its cached disk copies.
    constexpr int context = 4096;
    constexpr int top_k = 16;
    ColdKvPool limited({row_bytes}, top_k, context, page_bytes * (top_k + 38) + 4095, 0, 0, path.c_str());
    ColdKvLayer layer(limited, limited.new_slot(), 0, KvFmt::Fp8, context);
    const auto table = layer.device_table();
    for (int p = 0; p < 65; ++p) {
        layer.prepare_write(p * kSdsaPageTokens, kSdsaPageTokens, nullptr);
        std::fill_n(table[p], row_bytes * kSdsaPageTokens, uint8_t(p + 1));
    }
    expect(layer.spilled() && !table[0] && !table[31], "batch eviction clears mapped table entries");
    std::vector<int32_t> indices{0, 0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 992};
    for (int repeat = 0; repeat < 2; ++repeat) {
        layer.prepare_read(2048, indices.data(), top_k, nullptr);
        for (const int32_t key : indices) {
            const int page = key / kSdsaPageTokens;
            expect(table[page] && table[page][row_bytes] == page + 1, "parallel load and cached replay preserve bytes");
        }
        layer.finish_read(nullptr);
        expect(!table[0], "staging addresses are cleared between launches");
    }
    expect(!layer.prepare_read_all(nullptr), "a layer beyond staging capacity stays demand-paged");
    layer.prepare_write(16, 1, nullptr);
    expect(table[0] && table[0][0] == 1, "rewriting a spilled boundary page preserves its prefix");
    layer.trim(12 * kSdsaPageTokens);
    expect(layer.prepare_read_all(nullptr) && table[1][0] == 2 && table[10][0] == 11, "small layer spills stage in one batch");
    expect(!layer.all_in_vram(), "disk reads backed by mapped RAM keep TC disabled");
    layer.finish_read(nullptr);
    layer.trim(32);
    expect(table[0] && !table[1] && !layer.spilled(), "trim clears pages beyond the retained prefix");
}
void test_restore_spilled_page() {
    constexpr int context = 4096, tokens = kSdsaPageTokens;
    const auto utf8 = std::filesystem::current_path().u8string();
    const std::string path(utf8.begin(), utf8.end());
    ColdKvPool pool({row_bytes}, 16, context, page_bytes * (16 + 38) + 4095, 0, 0, path.c_str());
    ColdKvLayer layer(pool, pool.new_slot(), 0, KvFmt::Fp8, context);
    const auto table = layer.device_table();
    std::vector<uint8_t> data(row_bytes * tokens, 11);
    for (int p = 0; p < 65; ++p) layer.restore_page_ram(p, data.data(), tokens);
    pool.publish_tables(nullptr);
    expect(layer.spilled() && !table[0], "RAM-only restore can spill old pages");
    const int32_t key = 0;
    layer.prepare_read(context - 1, &key, 1, nullptr);
    expect(table[0] && table[0][0] == 11, "cache the first NVMe version");
    layer.finish_read(nullptr);

    std::fill(data.begin(), data.end(), uint8_t{77});
    layer.restore_page_ram(0, data.data(), 1);
    pool.publish_tables(nullptr);
    expect(table[0] && table[0][0] == 77 && table[0][row_bytes] == 0,
           "partial restore replaces a spilled page and zeroes the unprovided rows");
    for (int p = 65; p < context / tokens; ++p) layer.restore_page_ram(p, data.data(), tokens);
    pool.publish_tables(nullptr);
    expect(!table[0], "rewritten page was spilled again");
    layer.prepare_read(context - 1, &key, 1, nullptr);
    expect(table[0] && table[0][0] == 77 && table[0][row_bytes] == 0,
           "readback uses the rewritten extent instead of the old cached copy");
    layer.finish_read(nullptr);
}
void test_low_ram_disk(bool enabled) {
    const auto utf8 = std::filesystem::current_path().u8string();
    const std::string path(utf8.begin(), utf8.end());
    constexpr int context = 32768;
    constexpr int top_k = 2048;
    constexpr int bytes = int(kv_row_bytes(KvFmt::Bf16));
    // The full staging set is 32 MiB. Reserving it in VRAM leaves only
    // the I/O bounce in RAM, so a 16 MiB RAM budget can still start.
    ColdKvPool pool({bytes}, top_k, context, 16 * MiB, 32 * MiB, 32 * MiB, path.c_str());
    ColdKvLayer layer(pool, pool.new_slot(), 0, KvFmt::Bf16, context);
    const auto table = layer.device_table();
    for (int p = 0; p <= 512; ++p) {
        layer.prepare_write(p * kSdsaPageTokens, kSdsaPageTokens, nullptr);
        std::fill_n(table[p], bytes * kSdsaPageTokens, uint8_t(p % 251 + 1));
    }
    expect(layer.spilled(), "low RAM produced an actual direct I/O spill");
    pool.begin_prefill(16 * MiB, nullptr, 0, pool.prefill_stage_reserve());
    layer.stage_ram_for_prefill(nullptr);
    expect(layer.prepare_read_all(nullptr), "low RAM stages a layer in reserved VRAM");
    expect(layer.all_in_vram() == enabled, "TC requires both resident RAM and disk reads to be staged in VRAM");
    expect(cuda_stub::in_device(table[0], bytes) && table[0][0] == 1 && table[31][bytes] == 32,
           "bounce buffers preserved the staged pages in VRAM");
    layer.finish_read(nullptr);
    expect(!layer.all_in_vram(), "unmaterialized spills cannot be treated as VRAM pages");
    expect(!table[0], "VRAM staging does not leave a transient page mapped");
    layer.unstage_ram_for_prefill(nullptr);
    pool.end_prefill(nullptr);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        test_hot_and_prefill();
        expect(cuda_stub::state().used == 0, "device slabs were released");
        test_prefill_slab_sizes();
        const bool disabled = argc == 2 && std::string_view(argv[1]) == "--expect-stage-disabled";
        test_empty_prefill_reserve(!disabled);
        test_ram_prefill_staging(!disabled);
        test_disk();
        test_long_restore(5120);
        test_long_restore(10240);
        test_restore_spilled_page();
        test_low_ram_disk(!disabled);
        expect(cuda_stub::state().bad == 0, "CUDA copy directions match stub allocation types");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "HKV tier transitions and NVMe staging passed\n";
}
