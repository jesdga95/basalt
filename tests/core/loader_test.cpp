// The loader: file ranges land byte for byte in host memory and (with a device present) in device memory, on any
// alignment and size, with every conversion, from a path or a descriptor, with items coalesced, counted exactly once,
// copies of bytes the plan itself places run after its reads, its steps between the two, the reads that land on a card
// before those that land in RAM (the start's bar says which), and a failure or a cancel reported.  The host cases need no GPU.
#include "loader_test_fixture.hpp"

#include "basalt/core/loader.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/core/shared_ram.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <random>
#include <thread>
#include <string>
#include <vector>


using namespace basalt::core;

namespace loader_test {

// ranges at every kind of offset and length, into one host buffer each
void host_ranges(const TestFile& f, int threads) {
    struct R { uint64_t off, len; };
    const R ranges[] = {{0, 4096}, {1, 5}, {4095, 2}, {12345, 3 << 20}, {4096, 16 << 20}, {777, (17 << 20) + 13},
                        {(5u << 20) + 3, 35u << 20}, {f.bytes.size() - 100, 100}, {0, f.bytes.size()}};
    LoadPlan plan;
    const int file = plan.file(f.path);
    std::vector<std::vector<uint8_t>> out;
    for (const R& r : ranges) out.emplace_back(r.len + 8, (uint8_t) 0xEE);
    std::atomic<int> completions{0};
    auto ready = std::make_shared<std::function<void()>>([&] {
        for (size_t i = 0; i < out.size(); ++i)
            if (std::memcmp(out[i].data(), f.bytes.data() + ranges[i].off, ranges[i].len) != 0) return;
        ++completions;
    });
    for (size_t i = 0; i < out.size(); ++i) {
        LoadItem it;
        it.file = file;
        it.off = ranges[i].off;
        it.bytes = ranges[i].len;
        it.host = out[i].data();
        it.ready = ready;
        plan.add(it);
    }
    Loader loader(threads);
    std::string err;
    check(loader.run(plan, err), "host ranges run");
    check(completions == 1, "group completes once after every host piece lands");
    for (size_t i = 0; i < out.size(); ++i) {
        check(std::memcmp(out[i].data(), f.bytes.data() + ranges[i].off, ranges[i].len) == 0, "host range bytes");
        check(out[i][ranges[i].len] == 0xEE, "host range wrote past its end");
    }
}

// Interleaved host groups, a converted range split over several tasks, and a
// second-round copy. No worker examines another group's in-progress bytes.
void grouped_reads(const TestFile& f) {
    constexpr size_t size = (5ull << 20) + 16;
    for (int threads : {1, 8}) {
        LoadPlan bundle;
        const int file = bundle.file(f.path);
        std::vector<uint8_t> raw(2 * size), halves(size / 2), copy(2 * size, 0xbb);
        std::atomic<int> a{0}, b{0}, copied{0};
        const auto raw_ready = std::make_shared<std::function<void()>>([&] {
            if (std::memcmp(raw.data(), f.bytes.data() + 11, size) == 0 &&
                std::memcmp(raw.data() + size, f.bytes.data() + 3 * size, size) == 0)
                ++a;
        });
        const auto half_ready = std::make_shared<std::function<void()>>([&] {
            for (size_t i = 0; i < size / 4; ++i)
                if (std::memcmp(halves.data() + i * 2, f.bytes.data() + size + 4 * i + 2, 2) != 0)
                    return;
            ++b;
        });
        LoadItem read;
        read.file = file;
        read.off = 11;
        read.host = raw.data();
        read.bytes = size;
        read.ready = raw_ready;
        bundle.add(read);
        LoadItem half;
        half.file = file;
        half.off = size;
        half.host = halves.data();
        half.bytes = size;
        half.conv = Conv::Bf16High;
        half.ready = half_ready;
        bundle.add(half);
        read.off = 3 * size;
        read.host = raw.data() + size;
        bundle.add(read);
        bool after = false;
        bundle.after_reads([&](std::string&) {
            after = a == 1 && b == 1 && copied == 0 && copy.front() == 0xbb && copy.back() == 0xbb;
            return after;
        });
        LoadPlan plan;
        plan.append(bundle);
        LoadItem mirror;
        mirror.host = copy.data();
        mirror.from = raw.data();
        mirror.bytes = raw.size();
        mirror.ready = std::make_shared<std::function<void()>>([&] { ++copied; });
        plan.add(mirror);
        Loader loader(threads);
        std::string err;
        check(loader.run(plan, err) && after && copy == raw && copied == 0,
              "distinct completions see all converted and raw pieces before steps and memory copies");
    }
    for (bool throwing : {false, true}) {
        Loader loader(4);
        LoadPlan plan;
        std::vector<uint8_t> tmp(8192), out(8192, 0xee);
        std::atomic<int> called{0};
        bool step = false;
        LoadItem read;
        read.file = plan.file(f.path);
        read.bytes = 4096;
        read.host = tmp.data();
        read.ready = std::make_shared<std::function<void()>>([&] { ++called; if (throwing) throw 1; });
        plan.add(read);
        read.off = throwing ? 8192 : f.bytes.size() - 4095;
        read.host += 4096;
        plan.add(read);
        plan.after_reads([&](std::string&) { step = true; return true; });
        LoadItem mirror;
        mirror.host = out.data();
        mirror.from = tmp.data();
        mirror.bytes = tmp.size();
        plan.add(mirror);
        std::string err;
        check(!loader.run(plan, err) && !err.empty() && !step && called == int(throwing) &&
              std::all_of(out.begin(), out.end(), [](uint8_t v) { return v == 0xee; }),
              "a short grouped read or thrown completion suppresses steps and all copies");
    }
}

// adjacent items in the file and the destination become one; the count follows
void coalescing(const TestFile& f) {
    LoadPlan plan;
    const int file = plan.file(f.path);
    std::vector<uint8_t> dst(1 << 20);
    for (int i = 0; i < 8; ++i) {
        LoadItem it;
        it.file = file;
        it.off = 4096 + (uint64_t) i * 1000;
        it.bytes = 1000;
        it.host = dst.data() + i * 1000;
        plan.add(it);
    }
    check(plan.items().size() == 1 && plan.items()[0].bytes == 8000, "adjacent items coalesce");
    LoadItem gap;
    gap.file = file;
    gap.off = 20000;
    gap.bytes = 10;
    gap.host = dst.data() + 9000;
    gap.count = 0;
    plan.add(gap);
    check(plan.items().size() == 2 && plan.counted() == 8000, "a gap starts an item; a count of 0 adds nothing");
    int completed = 0;
    gap.ready = std::make_shared<std::function<void()>>([&] { ++completed; });
    for (int i = 0; i < 2; ++i) {
        gap.off += gap.bytes;
        gap.host += gap.bytes;
        plan.add(gap);
    }
    check(plan.items().size() == 3 && plan.items().back().bytes == 20, "coalescing respects completion groups");
    Loader loader;
    std::string err;
    check(loader.run(plan, err), "coalesced run");
    check(completed == 1, "a coalesced group completes once");
    check(loader.run(plan, err) && completed == 2, "each run counts its own pieces");
    check(std::memcmp(dst.data(), f.bytes.data() + 4096, 8000) == 0, "coalesced bytes");
}

// Reads whose memory another thread is still backing: they wait for it, follow a span that landed elsewhere than planned,
// and fail the run when nothing could back it.
void host_spans(const TestFile& f) {
    constexpr uint64_t kBytes = (18ull << 20) + 77;
    std::vector<uint8_t> planned(2 * kBytes, (uint8_t) 0xEE), other(kBytes + 1, (uint8_t) 0xEE);
    for (uint8_t* second : {planned.data() + kBytes, other.data(), (uint8_t*) nullptr}) {
        std::shared_ptr<HostSpan> spans[2];
        LoadPlan plan;
        for (size_t i = 0; i < 2; ++i) {
            spans[i] = std::make_shared<HostSpan>(planned.data() + i * kBytes);
            LoadItem it;
            it.file = plan.file(f.path);
            it.off = 5 + i * kBytes;
            it.bytes = kBytes;
            it.host = planned.data() + i * kBytes;
            it.span = spans[i];
            plan.add(it);
        }
        check(plan.items().size() == 2, "host spans: ranges of two spans stay two");
        std::thread backing([&] {
            for (size_t i = 0; i < 2; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                spans[i]->backed(i == 0 ? planned.data() : second);
            }
        });
        Loader loader(4);
        std::string err;
        const bool ok = loader.run(plan, err);
        backing.join();
        check(ok == (second != nullptr), "host spans: a run ends as its spans were backed");
        check(ok || err.find("host memory") != std::string::npos, "host spans: a span nothing backs is named");
        if (!ok) continue;
        check(std::memcmp(planned.data(), f.bytes.data() + 5, kBytes) == 0, "host spans: a span where it was planned");
        check(std::memcmp(second, f.bytes.data() + 5 + kBytes, kBytes) == 0, "host spans: a span's bytes where it landed");
        check(other[kBytes] == 0xEE, "host spans: a read stays in its span");
        std::fill(planned.begin(), planned.end(), (uint8_t) 0xEE);
    }
}

// The bar's share per destination comes from the plan: what each item counts, summed where it lands, the main card
// first, the other cards by ordinal, then RAM; a card the plan writes is listed though it counts nothing.  No device
// is touched: the plan is only described.
void shares_by_target() {
    LoadPlan plan;
    const int file = plan.file("unused.bin");
    std::vector<uint8_t> host(1 << 16);
    alignas(16) static uint8_t fake_dev[4][256];   // destinations the plan names, never written
    const auto add = [&](void* dev, int device, uint8_t* h, uint64_t off, uint64_t bytes, uint64_t count, Conv conv) {
        LoadItem it;
        it.file = file;
        it.off = off;
        it.bytes = bytes;
        it.dev = dev;
        it.device = device;
        it.host = h;
        it.conv = conv;
        it.count = count;
        plan.add(it);
    };
    add(nullptr, 0, host.data(), 0, 1000, LoadItem::kOut, Conv::Copy);           // RAM first in the plan
    add(fake_dev[0], 2, nullptr, 4096, 200, LoadItem::kOut, Conv::Copy);         // a second card
    add(fake_dev[1], 1, nullptr, 8192, 400, LoadItem::kOut, Conv::Bf16High);     // the main card: 200 bytes land
    add(fake_dev[2], 3, nullptr, 9000, 64, 0, Conv::Copy);                       // a card that counts nothing
    add(nullptr, 0, host.data() + 2000, 20000, 500, 0, Conv::Copy);              // a RAM image counted elsewhere
    add(fake_dev[3], 1, nullptr, 30000, 100, LoadItem::kOut, Conv::Copy);
    const auto got = plan.counted_by_target(1);
    const std::vector<std::pair<std::string, uint64_t>> want = {{"cuda1", 300}, {"cuda2", 200}, {"cuda3", 0}, {"ram", 1000}};
    check(got == want, "shares: per destination, the main card first, then by ordinal, then ram");
    uint64_t sum = 0;
    for (const auto& [t, b] : got) sum += b;
    check(sum == plan.counted(), "shares: they sum to the plan's count");
    LoadPlan cards_only;
    LoadItem it;
    it.file = cards_only.file("unused.bin");
    it.bytes = 10;
    it.dev = fake_dev[0];
    cards_only.add(it);
    check(cards_only.counted_by_target(0) == std::vector<std::pair<std::string, uint64_t>>{{"cuda0", 10}},
          "shares: no ram share when the plan writes no host memory");

    // an item that names its part counts there, not in its destination's share; parts and ram are listed as queued,
    // after the cards, and a named item does not join its unnamed neighbour
    static const char* const kPart = "n-gram table";
    LoadPlan named;
    const int nf = named.file("unused.bin");
    const auto host_item = [&](uint64_t off, uint64_t bytes, uint8_t* at, const char* part) {
        LoadItem h;
        h.file = nf;
        h.off = off;
        h.bytes = bytes;
        h.host = at;
        h.part = part;
        named.add(h);
    };
    host_item(0, 4096, host.data(), kPart);
    host_item(4096, 4096, host.data() + 4096, kPart);       // joins the item before it
    host_item(8192, 1000, host.data() + 8192, nullptr);     // adjacent in file and memory, another part: its own item
    LoadItem card;
    card.file = nf;
    card.off = 20000;
    card.bytes = 300;
    card.dev = fake_dev[0];
    named.add(card);
    check(named.items().size() == 3 && named.items()[0].bytes == 8192, "parts: only items of one part join");
    const std::vector<std::pair<std::string, uint64_t>> parts = {{"cuda0", 300}, {"n-gram table", 8192}, {"ram", 1000}};
    check(named.counted_by_target(0) == parts, "parts: a named part is a share of its own, after the cards, as queued");
}

// A table kept whole in RAM: its memory is taken at open and reads as zeros, its bytes come with the plan's run.
void ram_table(const TestFile& f) {
    const uint64_t off = 4096 * 3, bytes = ((uint64_t) 5 << 20) + 1234;
    RamTable table;
    LoadPlan plan;
    std::string err;
    check(table.open(f.path, off, bytes, RamTable::kNgramPart, plan, err), "ram table: open");
    check(table.data() != nullptr && table.bytes() == bytes, "ram table: the memory is taken at open");
    bool zeros = table.data() != nullptr;
    for (uint64_t i = 0; zeros && i < bytes; i += 997) zeros = table.data()[i] == 0;
    check(zeros, "ram table: reads as zeros before the pass");
    check(plan.counted() == bytes && plan.counted_by_target(0) ==
              std::vector<std::pair<std::string, uint64_t>>{{RamTable::kNgramPart, bytes}},
          "ram table: its bytes are a part of the plan under its own name");
    Loader loader;
    check(loader.run(plan, err), "ram table: the plan's run");
    check(table.data() != nullptr && std::memcmp(table.data(), f.bytes.data() + off, (size_t) bytes) == 0,
          "ram table: the file's bytes after the pass");
    check(table.held() || table.device() == nullptr, "ram table: no device address without the driver's hold");
    table.close();
    check(table.data() == nullptr && table.bytes() == 0 && !table.held(), "ram table: closed");
    LoadPlan none;
    check(table.open(f.path, off, 0, RamTable::kNgramPart, none, err) && table.data() == nullptr && none.empty(),
          "ram table: no bytes, no memory and nothing queued");
    check(!table.open(f.path, f.bytes.size() - 10, 11, RamTable::kNgramPart, none, err) && !err.empty(),
          "ram table: a range past the end of the file is refused");
}

// Two replicas sharing one RAM table via a share group: owner reads once, attacher skips the read and sees identical bytes.
void ram_table_shared(const TestFile& f) {
    const uint64_t off = 4096 * 2, bytes = ((uint64_t) 4 << 20) + 777;
    const std::string group = "loader-test-share-" + std::to_string((unsigned long long) (uintptr_t) &f);
    RamTable owner;
    LoadPlan owner_plan;
    std::string err;
    check(owner.open_shared(f.path, off, bytes, RamTable::kNgramPart, owner_plan, group, err),
          "ram table shared: owner open");
    check(!owner.attached() && owner_plan.counted() == bytes,
          "ram table shared: owner queues the file read");

    RamTable attacher;
    LoadPlan attach_plan;
    std::string attach_err;
    bool attach_ok = false;
    std::thread t([&] {
        attach_ok = attacher.open_shared(f.path, off, bytes, RamTable::kNgramPart, attach_plan, group, attach_err,
                                         /*defer_attach=*/true);
    });

    Loader loader;
    check(loader.run(owner_plan, err), "ram table shared: owner load run");
    t.join();
    check(attach_ok, "ram table shared: attacher open");
    check(!attacher.attached(), "ram table shared: attacher is pending until awaited");
    check(attacher.await_ready(attach_err), "ram table shared: attacher await");
    check(attacher.attached() && attach_plan.empty() && attach_plan.counted() == 0,
          "ram table shared: attacher queues no duplicate read");
    check(attacher.data() != nullptr && attacher.bytes() == bytes &&
              std::memcmp(attacher.data(), f.bytes.data() + off, (size_t) bytes) == 0,
          "ram table shared: attacher reads the exact file bytes");
    attacher.close();
    owner.close();
}


void conversions(const TestFile& f) {
    const uint64_t n = 4096 * 5 + 8;   // elements: whole, at an odd file offset
    const uint64_t off = 4099;
    for (Conv c : {Conv::Bf16High, Conv::ToF16, Conv::WidenF16, Conv::Bf16ToF32}) {
        const uint64_t in = n * (c == Conv::Bf16High || c == Conv::ToF16 ? 4 : 2);
        std::vector<uint8_t> out(conv_out_bytes(c, in));
        LoadPlan plan;
        LoadItem it;
        it.file = plan.file(f.path);
        it.off = off;
        it.bytes = in;
        it.host = out.data();
        it.conv = c;
        plan.add(it);
        Loader loader;
        std::string err;
        check(loader.run(plan, err), "conversion run");
        const uint8_t* src = f.bytes.data() + off;
        bool ok = true;
        for (uint64_t i = 0; i < n && ok; ++i) {
            switch (c) {
                case Conv::Bf16High: ok = std::memcmp(out.data() + i * 2, src + i * 4 + 2, 2) == 0; break;
                case Conv::ToF16: {
                    float v;
                    std::memcpy(&v, src + i * 4, 4);
                    const uint16_t h = basalt::kernels::f16_from_f32(v);
                    ok = std::memcmp(out.data() + i * 2, &h, 2) == 0;
                    break;
                }
                case Conv::WidenF16: {
                    uint16_t h;
                    std::memcpy(&h, src + i * 2, 2);
                    const float v = basalt::kernels::f32_from_f16(h);
                    ok = std::memcmp(out.data() + i * 4, &v, 4) == 0;
                    break;
                }
                case Conv::Bf16ToF32: {
                    uint16_t h;
                    std::memcpy(&h, src + i * 2, 2);
                    const uint32_t v = (uint32_t) h << 16;
                    ok = std::memcmp(out.data() + i * 4, &v, 4) == 0;
                    break;
                }
                default: break;
            }
        }
        check(ok, "converted elements");
    }
}

// bf16 -> ggml's block formats over several of a conversion's pieces, to host and to device memory, against ggml's reference rules
void bf16_blocks(Conv conv) {
    const bool q8 = conv == Conv::Bf16ToQ8_0;
    const char* tag = q8 ? "q8_0" : "q4_0";
    const int bb = q8 ? 34 : 18;            // bytes a block of 32
    const uint64_t n = (5ull << 20) + 96;   // elements, whole blocks; three 4 MiB pieces and a tail
    const uint64_t off = 4098;
    std::vector<uint16_t> vals(n);
    std::mt19937 rng(11);
    std::normal_distribution<float> g(0.f, 0.02f);
    for (uint64_t i = 0; i < n; ++i) {
        const float x = i % 4096 < 32 ? 0.f : g(rng);   // an all-zero block too
        uint32_t u;
        std::memcpy(&u, &x, 4);
        vals[i] = (uint16_t) (u >> 16);
    }
    const std::string path = (std::filesystem::current_path() / (std::string("loader_") + tag + "_test.bin")).string();
    {
        std::vector<uint8_t> pad(off, 0x5a);
        std::FILE* fp = basalt::platform::open_file_utf8(path, "wb");
        check(fp != nullptr, "open block test file");
        if (fp == nullptr) return;
        check(std::fwrite(pad.data(), 1, pad.size(), fp) == pad.size() &&
                  std::fwrite(vals.data(), 2, vals.size(), fp) == vals.size(),
              "write block test file");
        std::fclose(fp);
    }
    std::vector<uint8_t> want(n / 32 * (uint64_t) bb);
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.f, mx = 0.f, x[32];
        for (int i = 0; i < 32; ++i) {
            const uint32_t u = (uint32_t) vals[b * 32 + i] << 16;
            std::memcpy(&x[i], &u, 4);
            if (amax < std::fabs(x[i])) { amax = std::fabs(x[i]); mx = x[i]; }
        }
        uint8_t* o = &want[b * (uint64_t) bb];
        if (q8) {   // ggml's quantize_row_q8_0_ref
            const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
            const uint16_t dh = basalt::kernels::f16_from_f32(d);
            std::memcpy(o, &dh, 2);
            for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) roundf(x[i] * id);
        } else {    // ggml's quantize_row_q4_0_ref
            const float d = mx / -8.f, id = d ? 1.f / d : 0.f;
            const uint16_t dh = basalt::kernels::f16_from_f32(d);
            std::memcpy(o, &dh, 2);
            for (int i = 0; i < 16; ++i) {
                const int x0 = std::min(15, (int) (int8_t) (x[i] * id + 8.5f));
                const int x1 = std::min(15, (int) (int8_t) (x[16 + i] * id + 8.5f));
                o[2 + i] = (uint8_t) (x0 | (x1 << 4));
            }
        }
    }
    check(conv_out_bytes(conv, n * 2) == want.size(), q8 ? "q8_0 output bytes" : "q4_0 output bytes");
    for (const bool to_dev : {false, true}) {
        if (to_dev && !has_device()) continue;
        std::vector<uint8_t> got(want.size());
        void* dev = nullptr;
        if (to_dev && cudaMalloc(&dev, got.size()) != cudaSuccess) {
            check(false, "block device buffer");
            continue;
        }
        LoadPlan plan;
        LoadItem it;
        it.file = plan.file(path);
        it.off = off;
        it.bytes = n * 2;
        if (to_dev) it.dev = dev;
        else it.host = got.data();
        it.conv = conv;
        plan.add(it);
        Loader loader;
        std::string err;
        check(loader.run(plan, err), q8 ? "q8_0 run" : "q4_0 run");
        if (to_dev) {
            cudaMemcpy(got.data(), dev, got.size(), cudaMemcpyDeviceToHost);
            cudaFree(dev);
        }
        check(got == want, to_dev ? (q8 ? "q8_0 blocks on the device" : "q4_0 blocks on the device")
                                  : (q8 ? "q8_0 blocks in host memory" : "q4_0 blocks in host memory"));
    }
    {   // a range that is not whole blocks
        std::vector<uint8_t> out(64);
        LoadPlan plan;
        LoadItem it;
        it.file = plan.file(path);
        it.bytes = 100;
        it.host = out.data();
        it.conv = conv;
        plan.add(it);
        Loader loader;
        std::string err;
        check(!loader.run(plan, err), q8 ? "a q8_0 range of partial blocks is refused" : "a q4_0 range of partial blocks is refused");
    }
    std::filesystem::remove(path);
}

void errors(const TestFile& f) {
    std::vector<uint8_t> dst(4096);
    {   // a read past the end of the file
        LoadPlan plan;
        LoadItem it;
        it.file = plan.file(f.path);
        it.off = f.bytes.size() - 10;
        it.bytes = 100;
        it.host = dst.data();
        bool finished = false;
        it.ready = std::make_shared<std::function<void()>>([&] { finished = true; });
        plan.add(it);
        Loader loader;
        std::string err;
        check(!loader.run(plan, err) && !err.empty(), "a read past the end fails with a reason");
        check(!finished, "a failed read does not publish its group");
    }
    {   // a file that is not there
        LoadPlan plan;
        LoadItem it;
        it.file = plan.file(f.path + ".missing");
        it.bytes = 10;
        it.host = dst.data();
        plan.add(it);
        Loader loader;
        std::string err;
        check(!loader.run(plan, err), "a missing file fails");
    }
    {   // an item with no destination
        LoadPlan plan;
        LoadItem it;
        it.file = plan.file(f.path);
        it.bytes = 10;
        plan.add(it);
        Loader loader;
        std::string err;
        check(!loader.run(plan, err), "an item without a destination fails");
    }
}

// 4 KiB aligned host buffers, offsets and lengths: the read goes straight into the destination
void host_aligned(const TestFile& f) {
    constexpr size_t kLen = 20u << 20;
    uint8_t* dst = (uint8_t*) basalt::platform::alloc_aligned(kLen + 4096, 4096);
    check(dst != nullptr, "aligned allocation");
    if (dst == nullptr) return;
    std::memset(dst, 0xEE, kLen + 4096);
    for (int threads : {1, 4}) {
        LoadPlan plan;
        const int file = plan.file(f.path);
        for (size_t at = 0; at < kLen; at += 4u << 20) {   // several items, each a whole number of blocks
            LoadItem it;
            it.file = file;
            it.off = 8192 + at;
            it.bytes = 4u << 20;
            it.host = dst + at;
            plan.add(it);
        }
        check(plan.items().size() == 1, "aligned host items join into one read");
        Loader loader(threads);
        std::string err;
        check(loader.run(plan, err), "aligned host run");
        check(std::memcmp(dst, f.bytes.data() + 8192, kLen) == 0, "aligned host bytes");
        check(dst[kLen] == 0xEE, "aligned host write past its end");
        std::memset(dst, 0xEE, kLen);
    }
    basalt::platform::free_aligned(dst);
}

// two device items whose addresses touch are two items: one copy cannot span two allocations
void adjacent_device_allocations() {
    LoadPlan plan;
    const int file = plan.file("unused");
    LoadItem a;
    a.file = file;
    a.off = 0;
    a.bytes = 4096;
    a.dev = (void*) 0x100000;
    a.device = 0;
    plan.add(a);
    LoadItem b = a;
    b.off = 4096;
    b.dev = (void*) (0x100000 + 4096);
    plan.add(b);
    check(plan.items().size() == 2, "touching device items stay separate");
    LoadPlan host;
    uint8_t buf[8192];
    LoadItem c;
    c.file = host.file("unused");
    c.bytes = 4096;
    c.host = buf;
    host.add(c);
    c.off = 4096;
    c.host = buf + 4096;
    host.add(c);
    check(host.items().size() == 1, "touching host items join");
    LoadPlan other;
    LoadItem d = a;
    d.file = other.file("second");
    other.add(d);
    d.file = other.file("unused");
    other.add(d);
    plan.append(other);
    check(plan.files().size() == 2 && plan.items().size() == 4 && plan.items()[2].file == 1 && plan.items()[3].file == 0,
          "an appended plan's files are taken in");
    LoadPlan twice;   // a range a device item reads already becomes a copy of its destination; another stays a read
    LoadItem e = a;
    e.file = twice.file("unused");
    e.conv = Conv::Bf16High;
    twice.add(e);
    LoadPlan image;
    uint8_t img[8192];
    LoadItem h;
    h.file = image.file("unused");
    h.off = e.off;
    h.bytes = 4096;
    h.conv = Conv::Bf16High;
    h.host = img;
    image.add(h);
    h.off = 1 << 20;
    h.host = img + 2048;
    image.add(h);
    const uint64_t before = twice.counted();
    twice.append_reusing(image);
    const auto& t = twice.items();
    check(t.size() == 3 && t[2].from == nullptr && t[2].off == (1u << 20) && t[1].from == (const uint8_t*) e.dev &&
              t[1].from_device == 0 && t[1].bytes == 2048 && t[1].conv == Conv::Copy && t[1].host == img,
          "a range read for a device becomes a copy of it");
    check(twice.counted() == before + 2048, "a copy counts nothing, a read its bytes");
    LoadPlan grouped;
    h.file = grouped.file("unused");
    h.ready = std::make_shared<std::function<void()>>([] {});
    h.off = e.off;   // matches the device read
    h.host = img + 4096;
    grouped.add(h);
    h.off = 2 << 20;
    h.host = img + 6144;
    grouped.add(h);
    twice.append_reusing(grouped);
    check(t.size() == 5 && !t[3].from && !t[4].from && t[3].ready == h.ready && t[4].ready == h.ready &&
              t[3].conv == Conv::Bf16High && t[3].bytes == 4096 && twice.counted() == before + 3 * 2048,
          "a matching device range cannot move any part of a host completion group to the copy round");
    LoadPlan backing;
    h.file = backing.file("unused");
    h.off = e.off;
    h.ready.reset();
    h.span = std::make_shared<HostSpan>(h.host);
    backing.add(h);
    twice.append_reusing(backing);
    check(t.size() == 6 && !t[5].from && t[5].span == h.span && t[5].conv == Conv::Bf16High,
          "a device match must not bypass the backing wait of a host read");
    LoadPlan region;   // a device region's items to a host image of it
    uint8_t mirror[8192];
    LoadItem r = a;
    r.file = region.file("unused");
    region.add(r);
    r.dev = (void*) 0x900000;
    region.add(r);
    region.to_host((void*) 0x100000, 8192, mirror);
    check(region.items()[0].host == mirror && region.items()[0].dev == nullptr && region.items()[1].dev == (void*) 0x900000,
          "a region's items land in its host image, the others stay");
}

// copies of bytes the same plan reads run after the reads: a host copy of a host read, listed before it
void memory_sources(const TestFile& f) {
    for (int threads : {1, 8}) {
        constexpr uint64_t kLen = (20u << 20) + 77;
        std::vector<uint8_t> first(kLen), second(kLen);
        LoadPlan plan;
        LoadItem copy;
        copy.from = first.data();
        copy.bytes = kLen;
        copy.host = second.data();
        copy.count = 0;
        plan.add(copy);
        LoadItem read;
        read.file = plan.file(f.path);
        read.off = 333;
        read.bytes = kLen;
        read.host = first.data();
        plan.add(read);
        check(plan.counted() == kLen, "a copy counts what it is given");
        Loader loader(threads);
        std::string err;
        check(loader.run(plan, err) && std::memcmp(second.data(), f.bytes.data() + 333, kLen) == 0,
              "a host copy of a host read of the same plan");
    }
}

// a plan's steps run once its reads have landed and before its copies from memory; an appended plan brings its steps,
// a plan of steps alone runs them, and a step that fails fails the run
void steps(const TestFile& f) {
    for (int threads : {1, 8}) {
        constexpr uint64_t kLen = (20u << 20) + 77;
        std::vector<uint8_t> first(kLen), second(kLen, 0xEE);
        LoadPlan plan;
        LoadItem copy;
        copy.from = first.data();
        copy.bytes = kLen;
        copy.host = second.data();
        copy.count = 0;
        plan.add(copy);
        LoadPlan reads;
        LoadItem read;
        read.file = reads.file(f.path);
        read.off = 333;
        read.bytes = kLen;
        read.host = first.data();
        reads.add(read);
        int ran = 0;
        bool landed = false, before_copy = false;
        reads.after_reads([&](std::string&) {
            ++ran;
            landed = std::memcmp(first.data(), f.bytes.data() + 333, kLen) == 0;
            before_copy = second[0] == 0xEE && second[kLen - 1] == 0xEE;
            return true;
        });
        plan.append(reads);
        check(plan.steps().size() == 1, "an appended plan brings its steps");
        Loader loader(threads);
        std::string err;
        check(loader.run(plan, err), "a run with a step");
        check(ran == 1 && landed && before_copy, "a step runs once, after the reads and before the copies");
        check(std::memcmp(second.data(), f.bytes.data() + 333, kLen) == 0, "the copies after a step");
    }
    {
        LoadPlan only;
        bool ran = false;
        only.after_reads([&](std::string&) { ran = true; return true; });
        Loader loader;
        std::string err;
        check(!only.empty() && loader.run(only, err) && ran, "a plan of steps alone runs them");
    }
    {
        std::vector<uint8_t> dst(4096), out(4096, 0xEE);
        LoadPlan plan;
        LoadItem read;
        read.file = plan.file(f.path);
        read.bytes = dst.size();
        read.host = dst.data();
        plan.add(read);
        LoadItem copy;
        copy.from = dst.data();
        copy.bytes = dst.size();
        copy.host = out.data();
        copy.count = 0;
        plan.add(copy);
        plan.after_reads([](std::string& e) { e = "step refused"; return false; });
        Loader loader;
        std::string err;
        check(!loader.run(plan, err) && err == "step refused" && out[0] == 0xEE, "a failed step fails the run before the copies");
    }
}

void shared_ram_region() {
    using basalt::core::SharedRamRegion;
    const std::string group = "loader_test_sr_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string key = SharedRamRegion::make_key(group, "tst", 0x123456789abcdef0ull);
    constexpr uint64_t kCap = 4ull << 20;

    SharedRamRegion owner;
    check(owner.open(key, kCap, "test region") && owner.valid() && owner.is_owner() && owner.capacity() == kCap,
          "SharedRamRegion owner open");
    if (!owner.valid()) return;
    std::memset(owner.data(), 0x5A, 4096);
    owner.data()[kCap - 1] = 0xA5;

    // Attacher waits until owner calls mark_ready(), then sees identical bytes.
    std::atomic<bool> attach_ok{false};
    std::atomic<bool> attach_is_owner{true};
    std::atomic<bool> attach_bytes_ok{false};
    std::thread attacher_thread([&] {
        SharedRamRegion att;
        if (att.open(key, kCap, "test region")) {
            attach_ok.store(true);
            attach_is_owner.store(att.is_owner());
            attach_bytes_ok.store(att.data()[0] == 0x5A && att.data()[4095] == 0x5A && att.data()[kCap - 1] == 0xA5);
            att.close();
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    owner.mark_ready();
    attacher_thread.join();
    check(attach_ok.load() && !attach_is_owner.load() && attach_bytes_ok.load(),
          "SharedRamRegion attacher waits for mark_ready and shares pages");

    // Mismatched capacity must be rejected cleanly.
    SharedRamRegion bad_cap;
    check(!bad_cap.open(key, kCap + 4096, "test region"), "SharedRamRegion rejects mismatched capacity");
    owner.close();

    // Owner closing before mark_ready() must wake and fail waiting attacher cleanly.
    const std::string fail_key = SharedRamRegion::make_key(group, "tst", 0xfedcba9876543210ull);
    SharedRamRegion abort_owner;
    check(abort_owner.open(fail_key, kCap, "abort region") && abort_owner.is_owner(), "SharedRamRegion abort owner open");
    // A late thread can create a new region if the owner closes first. Admission runs with the mapping held.
    std::promise<bool> mapped;
    auto attached = mapped.get_future();
    bool abort_att_res = true;
    std::thread abort_att([&] {
        SharedRamRegion att;
        bool admitted = false;
        abort_att_res = att.open(fail_key, kCap, "abort region", /*defer_attach=*/false, [&](bool creating, uint64_t) {
            admitted = true;
            mapped.set_value(!creating);
            return true;
        });
        if (!admitted) mapped.set_value(false);   // open failed before admission
    });
    const bool was_attacher = attached.get();
    abort_owner.close();
    abort_att.join();
    check(was_attacher && !abort_att_res, "SharedRamRegion attacher fails cleanly when owner closes before mark_ready");
}

void descriptor(const TestFile& f) {
    const int fd = basalt::platform::open_fd_utf8(f.path);
    check(fd >= 0, "open descriptor");
    if (fd < 0) return;
    std::vector<uint8_t> dst(100000);
    LoadPlan plan;
    LoadItem it;
    it.file = plan.file_fd(fd);
    it.off = 5000;
    it.bytes = dst.size();
    it.host = dst.data();
    plan.add(it);
    Loader loader;
    std::string err;
    check(loader.run(plan, err) && std::memcmp(dst.data(), f.bytes.data() + 5000, dst.size()) == 0, "a descriptor source");
    basalt::platform::close_fd(fd);
}

void retained_descriptor(const TestFile& f) {
    using basalt::platform::OpenedFile;
    std::weak_ptr<const OpenedFile> hold;
    std::vector<uint8_t> dst(100000);
    {
        Loader loader;
        {
            const auto file = OpenedFile::open(f.path);
            check(file != nullptr, "open the owned descriptor");
            if (!file) return;
            hold = file;
            LoadPlan source;
            LoadItem it;
            it.file = source.file(f.path, file);
            it.off = 5000;
            it.bytes = dst.size();
            it.host = dst.data();
            source.add(it);
            LoadPlan plan;
            plan.append(source);
            std::string err;
            check(loader.run(plan, err) && std::memcmp(dst.data(), f.bytes.data() + 5000, dst.size()) == 0,
                  "an appended plan reads the owned descriptor");
        }
        check(!hold.expired(), "the loader cache retains the descriptor after the plan releases it");
    }
    check(hold.expired(), "destroying the loader releases the cached descriptor");
}

void page_cache_policy() {
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t kUnlimited = ~uint64_t{0};
    check(!page_cache_fits(kPageCacheMinBytes - 1, 0, 512 * GiB, kUnlimited), "page cache policy rejects < 1 GiB");
    check(page_cache_fits(kPageCacheMinBytes, 0, kPageCacheMinBytes + kPageCacheMarginBytes, kUnlimited),
          "page cache policy accepts exact 1 GiB + margin");
    check(!page_cache_fits(kPageCacheMinBytes, 0, kPageCacheMinBytes + kPageCacheMarginBytes - 1, kUnlimited),
          "page cache policy rejects 1 byte short of available headroom");
    check(!page_cache_fits(kPageCacheMinBytes, 0, 512 * GiB, kPageCacheMinBytes + kPageCacheMarginBytes - 1),
          "page cache policy respects cgroup limit");
    check(page_cache_fits(50 * GiB, 30 * GiB, 80 * GiB + kPageCacheMarginBytes, 80 * GiB + kPageCacheMarginBytes),
          "page cache policy accounts for extra host allocations");
    check(!page_cache_fits(50 * GiB, 30 * GiB, 80 * GiB + kPageCacheMarginBytes - 1, kUnlimited),
          "page cache policy rejects insufficient headroom with host allocations");
    check(!page_cache_fits(UINT64_MAX - 10, 20, UINT64_MAX, UINT64_MAX), "page cache policy guards sum overflow");
    check(!page_cache_fits(UINT64_MAX - GiB, 0, UINT64_MAX, UINT64_MAX), "page cache policy guards margin overflow");
    const uint64_t prev_reserve = basalt::platform::ram_reserve();
    basalt::platform::set_ram_reserve(~uint64_t{0} >> 1);
    uint64_t avail_out = 1;
    check(!should_keep_page_cache(2 * GiB, 0, &avail_out) && avail_out == 0,
          "should_keep_page_cache honors ram_reserve headroom");
    basalt::platform::set_ram_reserve(prev_reserve);
}

}  // namespace loader_test

using namespace loader_test;

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // FAIL lines survive a crash with stdout on a pipe
    TestFile f((size_t) 40 << 20 | 777);
    host_ranges(f, 1);
    host_ranges(f, 8);
    coalescing(f);
    grouped_reads(f);
    host_spans(f);
    shares_by_target();
    ram_table(f);
    ram_table_shared(f);
    shared_ram_region();
    conversions(f);
    bf16_blocks(Conv::Bf16ToQ8_0);
    bf16_blocks(Conv::Bf16ToQ4_0);
    errors(f);
    host_aligned(f);
    adjacent_device_allocations();
    memory_sources(f);
    steps(f);
    descriptor(f);
    retained_descriptor(f);
    page_cache_policy();
    device(f);
    pinned_fallback(f);
    preallocated_staging(f);
    cards_first(f);
    std::printf("loader_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
