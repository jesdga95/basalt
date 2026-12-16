// The loader: file ranges land byte for byte in host memory and (with a device present) in device memory, on any
// alignment and size, with every conversion, from a path or a descriptor, with items coalesced, counted exactly once,
// copies of bytes the plan itself places run after its reads, its steps between the two, the reads that land on a card
// before those that land in RAM (the start's bar says which), and a failure or a cancel reported.  The host cases need no GPU.
#include "loader_test_fixture.hpp"

#include "basalt/core/loader.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/log.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <thread>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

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
    for (size_t i = 0; i < out.size(); ++i) {
        LoadItem it;
        it.file = file;
        it.off = ranges[i].off;
        it.bytes = ranges[i].len;
        it.host = out[i].data();
        plan.add(it);
    }
    Loader loader(threads);
    std::string err;
    check(loader.run(plan, err), "host ranges run");
    for (size_t i = 0; i < out.size(); ++i) {
        check(std::memcmp(out[i].data(), f.bytes.data() + ranges[i].off, ranges[i].len) == 0, "host range bytes");
        check(out[i][ranges[i].len] == 0xEE, "host range wrote past its end");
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
    Loader loader;
    std::string err;
    check(loader.run(plan, err), "coalesced run");
    check(std::memcmp(dst.data(), f.bytes.data() + 4096, 8000) == 0, "coalesced bytes");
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

// ---- cross-process shared RAM table (validation harness additions, fork-based) ----
//
// The thread test above cannot cover fd transfer, owner election between processes, or owner death.
// These fork-based cases run REAL separate processes against one share group: (A) three processes
// released through a barrier race the abstract-socket bind, exactly one must own and read; (B) the
// owner dies after handoff but before Ready, the attacher must fall back to a private copy and still
// read the exact bytes; (C) after the owner closes gracefully post-Ready, a live attacher keeps
// serving from the memfd, while a NEW process arriving after the listener is gone becomes a second
// owner with its own copy (the reattachment limit).
#ifndef _WIN32
namespace {
bool proc_touch(const std::string& path) {
    std::FILE* fh = std::fopen(path.c_str(), "wb");
    if (fh == nullptr) return false;
    std::fclose(fh);
    return true;
}
bool proc_wait_file(const std::string& path, int seconds) {
    for (int i = 0; i < seconds * 100; ++i) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}
std::string proc_read_file(const std::string& path) {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
void proc_write_result(const std::string& path, int attached, uint64_t counted, int ok) {
    std::FILE* fh = std::fopen(path.c_str(), "wb");
    if (fh != nullptr) {
        std::fprintf(fh, "attached=%d counted=%llu ok=%d\n", attached, (unsigned long long) counted, ok);
        std::fclose(fh);
    }
}
int proc_exit_code(pid_t pid) {
    int st = 0;
    while (::waitpid(pid, &st, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : -2;
}
bool proc_bytes_ok(const RamTable& t, const TestFile& f, uint64_t off, uint64_t bytes) {
    return t.data() != nullptr && t.bytes() == bytes && std::memcmp(t.data(), f.bytes.data() + off, (size_t) bytes) == 0;
}
// child-side common path: open (owner or attacher), run any queued read, verify, record the outcome
int proc_child_table(const TestFile& f, uint64_t off, uint64_t bytes, const std::string& group,
                     const std::string& result_path, int hold_seconds = 0) {
    RamTable t;
    LoadPlan plan;
    std::string err;
    if (!t.open_shared(f.path, off, bytes, RamTable::kNgramPart, plan, group, err)) return 3;
    if (!t.await_ready(err)) return 6;   // deferred attach: bytes are readable only from here on
    const uint64_t counted = plan.counted();
    const int attached = t.attached() ? 1 : 0;
    if (counted > 0) {
        Loader loader;
        if (!loader.run(plan, err)) return 4;
    }
    const int ok = proc_bytes_ok(t, f, off, bytes) ? 1 : 0;
    proc_write_result(result_path, attached, counted, ok);
    if (hold_seconds > 0) std::this_thread::sleep_for(std::chrono::seconds(hold_seconds));  // listener stays up
    return ok ? 0 : 5;
}
}  // namespace

void ram_table_shared_processes_race(const TestFile& f) {
    const uint64_t off = 4096 * 2, bytes = ((uint64_t) 16 << 20) + 777;
    const std::string group = "loader-test-proc-race-" + std::to_string((unsigned long long) ::getpid());
    int go[2] = {-1, -1};
    check(::pipe(go) == 0, "proc race: barrier pipe");
    if (go[0] < 0) return;
    pid_t kids[3] = {-1, -1, -1};
    std::string results[3];
    for (int i = 0; i < 3; ++i) {
        results[i] = f.path + ".race" + std::to_string(i);
        std::error_code ec;
        std::filesystem::remove(results[i], ec);
        pid_t pid = ::fork();
        if (pid == 0) {
            ::close(go[1]);
            char c = 0;
            if (::read(go[0], &c, 1) != 1) ::_exit(6);
            ::_exit(proc_child_table(f, off, bytes, group, results[i], 2));
        }
        kids[i] = pid;
    }
    ::close(go[0]);
    const char go_bytes[3] = {'g', 'g', 'g'};
    (void) ::write(go[1], go_bytes, 3);
    ::close(go[1]);
    int owners = 0, attachers = 0;
    for (int i = 0; i < 3; ++i) {
        check(kids[i] > 0 && proc_exit_code(kids[i]) == 0, "proc race: child succeeds");
        const std::string r = proc_read_file(results[i]);
        check(r.find("ok=1") != std::string::npos, "proc race: exact bytes in every process");
        if (r.find("attached=0 counted=" + std::to_string(bytes)) != std::string::npos) ++owners;
        if (r.find("attached=1 counted=0") != std::string::npos) ++attachers;
        std::error_code ec;
        std::filesystem::remove(results[i], ec);
    }
    check(owners == 1, "proc race: exactly one owner reads the table");
    check(attachers == 2, "proc race: the other two attach and queue no read");
}

void ram_table_shared_owner_death(const TestFile& f) {
    const uint64_t off = 4096 * 2, bytes = ((uint64_t) 4 << 20) + 777;
    const std::string group = "loader-test-proc-death-" + std::to_string((unsigned long long) ::getpid());
    const std::string sig = f.path + ".sig-opened", result = f.path + ".death-b";
    std::error_code ec;
    std::filesystem::remove(sig, ec);
    std::filesystem::remove(result, ec);
    pid_t owner = ::fork();
    if (owner == 0) {
        RamTable t;
        LoadPlan plan;
        std::string err;
        if (!t.open_shared(f.path, off, bytes, RamTable::kNgramPart, plan, group, err)) ::_exit(3);
        if (t.attached() || plan.counted() != bytes) ::_exit(4);
        if (!proc_touch(sig)) ::_exit(6);
        std::this_thread::sleep_for(std::chrono::seconds(2));
        ::_exit(9);  // dies after handoff, before Ready: no loader run, no cleanup
    }
    check(owner > 0 && proc_wait_file(sig, 15), "proc death: owner opened and signalled");
    pid_t attacher = ::fork();
    if (attacher == 0) ::_exit(proc_child_table(f, off, bytes, group, result));
    // reap the owner first: an unreaped zombie still answers kill(pid, 0), so the attacher's
    // liveness check would wait forever if the parent sat in waitpid(attacher) instead
    check(owner > 0 && proc_exit_code(owner) == 9, "proc death: owner died with its code");
    check(attacher > 0 && proc_exit_code(attacher) == 0, "proc death: attacher still succeeds");
    const std::string r = proc_read_file(result);
    check(r.find("attached=0 ") != std::string::npos,
          "proc death: attacher fell back to a private copy inside await_ready");
    check(r.find("ok=1") != std::string::npos, "proc death: fallback bytes are exact");
    std::filesystem::remove(sig, ec);
    std::filesystem::remove(result, ec);
}

void ram_table_shared_survivor(const TestFile& f) {
    const uint64_t off = 4096 * 2, bytes = ((uint64_t) 4 << 20) + 777;
    const std::string group = "loader-test-proc-survivor-" + std::to_string((unsigned long long) ::getpid());
    const std::string sig_ready = f.path + ".sig-ready", sig_attached = f.path + ".sig-attached";
    const std::string result_b = f.path + ".survivor-b", result_c = f.path + ".survivor-c";
    std::error_code ec;
    for (const std::string& p : {sig_ready, sig_attached, result_b, result_c}) std::filesystem::remove(p, ec);
    pid_t owner = ::fork();
    if (owner == 0) {
        RamTable t;
        LoadPlan plan;
        std::string err;
        if (!t.open_shared(f.path, off, bytes, RamTable::kNgramPart, plan, group, err)) ::_exit(3);
        if (t.attached() || plan.counted() != bytes) ::_exit(4);
        Loader loader;
        if (!loader.run(plan, err)) ::_exit(4);
        const int ok = proc_bytes_ok(t, f, off, bytes) ? 1 : 0;
        if (!proc_touch(sig_ready)) ::_exit(6);
        (void) proc_wait_file(sig_attached, 15);
        t.close();  // graceful owner unload: listener and its mapping go, pages live on in the attacher
        std::this_thread::sleep_for(std::chrono::seconds(1));
        ::_exit(ok ? 0 : 5);
    }
    check(owner > 0 && proc_wait_file(sig_ready, 15), "proc survivor: owner ready");
    pid_t attacher = ::fork();
    if (attacher == 0) {
        if (!proc_wait_file(sig_ready, 15)) ::_exit(6);
        RamTable t;
        LoadPlan plan;
        std::string err;
        if (!t.open_shared(f.path, off, bytes, RamTable::kNgramPart, plan, group, err)) ::_exit(3);
        if (!t.await_ready(err)) ::_exit(6);
        const uint64_t counted = plan.counted();
        const int attached = t.attached() ? 1 : 0;
        const int ok1 = proc_bytes_ok(t, f, off, bytes) ? 1 : 0;
        if (!proc_touch(sig_attached)) ::_exit(6);
        std::this_thread::sleep_for(std::chrono::seconds(3));  // the owner closes during this
        const int ok2 = proc_bytes_ok(t, f, off, bytes) ? 1 : 0;
        proc_write_result(result_b, attached, counted, ok1 && ok2 ? 1 : 0);
        ::_exit(ok1 && ok2 ? 0 : 5);
    }
    check(attacher > 0 && proc_wait_file(sig_attached, 15), "proc survivor: attacher attached");
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));  // owner has closed by now
    pid_t late = ::fork();
    if (late == 0) ::_exit(proc_child_table(f, off, bytes, group, result_c));
    check(late > 0 && proc_exit_code(late) == 0, "proc survivor: late process succeeds");
    check(attacher > 0 && proc_exit_code(attacher) == 0, "proc survivor: attacher survives the owner");
    check(owner > 0 && proc_exit_code(owner) == 0, "proc survivor: owner exits cleanly");
    const std::string rb = proc_read_file(result_b);
    check(rb.find("attached=1 counted=0 ok=1") != std::string::npos,
          "proc survivor: attacher served exact bytes before and after the owner closed");
    const std::string rc = proc_read_file(result_c);
    check(rc.find("attached=0 counted=" + std::to_string(bytes)) != std::string::npos,
          "proc survivor: a process arriving after the owner closed makes its own copy (reattachment limit)");
    check(rc.find("ok=1") != std::string::npos, "proc survivor: late copy bytes are exact");
    for (const std::string& p : {sig_ready, sig_attached, result_b, result_c}) std::filesystem::remove(p, ec);
}

// The owner dies and is deliberately NOT reaped while the attacher waits: a zombie still answers
// kill(pid, 0), so liveness must look at the process state, or the attacher waits for the full
// timeout. The attacher child arms an alarm so a hang fails this case in seconds, not 600 s.
void ram_table_shared_owner_zombie(const TestFile& f) {
    const uint64_t off = 4096 * 2, bytes = ((uint64_t) 4 << 20) + 777;
    const std::string group = "loader-test-proc-zombie-" + std::to_string((unsigned long long) ::getpid());
    const std::string sig = f.path + ".sig-zombie-opened", result = f.path + ".zombie-b";
    std::error_code ec;
    std::filesystem::remove(sig, ec);
    std::filesystem::remove(result, ec);
    pid_t owner = ::fork();
    if (owner == 0) {
        RamTable t;
        LoadPlan plan;
        std::string err;
        if (!t.open_shared(f.path, off, bytes, RamTable::kNgramPart, plan, group, err)) ::_exit(3);
        if (t.attached() || plan.counted() != bytes) ::_exit(4);
        if (!proc_touch(sig)) ::_exit(6);
        std::this_thread::sleep_for(std::chrono::seconds(1));
        ::_exit(9);  // dies before Ready; the parent leaves it as a zombie on purpose
    }
    check(owner > 0 && proc_wait_file(sig, 15), "proc zombie: owner opened and signalled");
    pid_t attacher = ::fork();
    if (attacher == 0) {
        ::alarm(30);
        ::_exit(proc_child_table(f, off, bytes, group, result));
    }
    // reap the attacher FIRST: the owner stays an unreaped zombie for the whole wait
    check(attacher > 0 && proc_exit_code(attacher) == 0, "proc zombie: attacher succeeds without a reap");
    check(owner > 0 && proc_exit_code(owner) == 9, "proc zombie: owner died with its code");
    const std::string r = proc_read_file(result);
    check(r.find("attached=0 ") != std::string::npos,
          "proc zombie: attacher fell back to a private copy inside await_ready");
    check(r.find("ok=1") != std::string::npos, "proc zombie: fallback bytes are exact");
    std::filesystem::remove(sig, ec);
    std::filesystem::remove(result, ec);
}
#endif  // !defined(_WIN32)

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
        plan.add(it);
        Loader loader;
        std::string err;
        check(!loader.run(plan, err) && !err.empty(), "a read past the end fails with a reason");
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

}  // namespace loader_test

using namespace loader_test;

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // FAIL lines survive a crash with stdout on a pipe
    TestFile f((size_t) 40 << 20 | 777);
    host_ranges(f, 1);
    host_ranges(f, 8);
    coalescing(f);
    shares_by_target();
    ram_table(f);
    ram_table_shared(f);
#ifndef _WIN32
    ram_table_shared_processes_race(f);
    ram_table_shared_owner_death(f);
    ram_table_shared_survivor(f);
    ram_table_shared_owner_zombie(f);
#endif
    conversions(f);
    bf16_blocks(Conv::Bf16ToQ8_0);
    bf16_blocks(Conv::Bf16ToQ4_0);
    errors(f);
    host_aligned(f);
    adjacent_device_allocations();
    memory_sources(f);
    steps(f);
    descriptor(f);
    device(f);
    pinned_fallback(f);
    cards_first(f);
    std::printf("loader_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
