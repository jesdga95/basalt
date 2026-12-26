// tests/platform/multi_direct_file_test.cpp - JSWQ multi-drive unbuffered reader unit & parity tests (CPU only).
#include "basalt/platform/multi_direct_file.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <queue>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint64_t fnv1a_pages(const uint8_t* buf, size_t len) {
    uint64_t h = 14695981039346656037ull;
    for (size_t off = 0; off < len; off += 4096) {
        const size_t n = std::min<size_t>(64, len - off);
        for (size_t i = 0; i < n; ++i) {
            h ^= buf[off + i];
            h *= 1099511628211ull;
        }
    }
    return h;
}

std::vector<uint8_t> make_splitmix_bytes(size_t bytes, uint64_t seed) {
    std::vector<uint8_t> out(bytes);
    uint64_t* words = reinterpret_cast<uint64_t*>(out.data());
    for (size_t i = 0; i < bytes / 8; ++i) words[i] = splitmix64(seed + i);
    return out;
}

bool write_bytes(const std::string& path, const uint8_t* data, size_t bytes) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, 1, bytes, f) == bytes;
    std::fclose(f);
    return ok;
}

// Discrete-event simulation of N heterogeneous drives fed at fixed queue depth QD under JswqScheduler.
struct SimResult {
    std::vector<double> shares;
    std::vector<double> est_bw;
    double aggregate_bw_bps = 0.0;
};

SimResult simulate_jswq(const std::vector<double>& true_bw_bps, int qd, uint32_t slab_bytes, int total_reads,
                        double jitter_frac) {
    using basalt::platform::JswqScheduler;
    const size_t nd = true_bw_bps.size();
    JswqScheduler sched(nd);
    std::vector<int> cands(nd);
    for (size_t i = 0; i < nd; ++i) cands[i] = (int) i;

    struct Ev {
        double done_us;
        int drive;
        uint32_t len;
        bool operator>(const Ev& o) const { return done_us > o.done_us; }
    };
    std::priority_queue<Ev, std::vector<Ev>, std::greater<Ev>> pq;
    std::vector<double> drive_free_us(nd, 0.0);
    double now = 0.0;
    int issued = 0, completed = 0;
    uint64_t rng = 0x123456789ABCDEF0ull;

    auto issue_one = [&] {
        const int d = sched.select(cands.data(), cands.size(), slab_bytes);
        CHECK(d >= 0 && (size_t) d < nd);
        sched.on_submit(d, slab_bytes, now);
        rng = splitmix64(rng);
        const double u = static_cast<double>(rng & 0xFFFFu) / 65535.0;
        const double factor = 1.0 + jitter_frac * (2.0 * u - 1.0);
        const double svc_us = (static_cast<double>(slab_bytes) / (true_bw_bps[(size_t) d] * factor)) * 1e6;
        const double start_us = std::max(now, drive_free_us[(size_t) d]);
        const double finish_us = start_us + svc_us;
        drive_free_us[(size_t) d] = finish_us;
        pq.push(Ev{finish_us, d, slab_bytes});
        ++issued;
    };

    while (issued < std::min(qd, total_reads)) issue_one();
    while (!pq.empty()) {
        const Ev ev = pq.top();
        pq.pop();
        now = ev.done_us;
        sched.on_complete(ev.drive, ev.len, ev.len, now, true);
        ++completed;
        if (issued < total_reads) issue_one();
    }

    SimResult res;
    res.shares.resize(nd);
    res.est_bw.resize(nd);
    for (size_t i = 0; i < nd; ++i) {
        const auto st = sched.stats((int) i);
        res.shares[i] = static_cast<double>(st.reads) / static_cast<double>(completed);
        res.est_bw[i] = st.bw_bps;
    }
    res.aggregate_bw_bps = (static_cast<double>(completed) * static_cast<double>(slab_bytes)) / (now * 1e-6);
    return res;
}

void test_jswq_convergence() {
    constexpr uint32_t kSlab = 4u << 20;
    // Asymmetric 13:7 ratio
    {
        const std::vector<double> bw = {6.5e9, 3.5e9};
        const SimResult r = simulate_jswq(bw, 16, kSlab, 600, 0.0);
        const double w0_star = bw[0] / (bw[0] + bw[1]);
        CHECK(std::fabs(r.shares[0] - w0_star) < 0.03);
        CHECK(r.aggregate_bw_bps > 0.96 * (bw[0] + bw[1]));
    }
    // 2:1 ratio with 10% jitter
    {
        const std::vector<double> bw = {6.0e9, 3.0e9};
        const SimResult r = simulate_jswq(bw, 16, kSlab, 800, 0.10);
        const double w0_star = bw[0] / (bw[0] + bw[1]);
        CHECK(std::fabs(r.shares[0] - w0_star) < 0.04);
        CHECK(r.aggregate_bw_bps > 0.95 * (bw[0] + bw[1]));
    }
    // 4:1 ratio across two drives
    {
        const std::vector<double> bw = {8.0e9, 2.0e9};
        const SimResult r = simulate_jswq(bw, 16, kSlab, 800, 0.05);
        const double w0_star = bw[0] / (bw[0] + bw[1]);
        CHECK(std::fabs(r.shares[0] - w0_star) < 0.04);
        CHECK(r.aggregate_bw_bps > 0.95 * (bw[0] + bw[1]));
    }
    // Three heterogeneous drives (4:2:1)
    {
        const std::vector<double> bw = {4.0e9, 2.0e9, 1.0e9};
        const SimResult r = simulate_jswq(bw, 24, kSlab, 1000, 0.05);
        const double sum = bw[0] + bw[1] + bw[2];
        for (size_t i = 0; i < 3; ++i) CHECK(std::fabs(r.shares[i] - bw[i] / sum) < 0.04);
        CHECK(r.aggregate_bw_bps > 0.94 * sum);
    }
}

void test_single_and_multi_file_parity() {
    using basalt::platform::Completion;
    using basalt::platform::DirectFile;
    using basalt::platform::DriveExtent;
    using basalt::platform::DriveSpec;
    using basalt::platform::MultiDirectFile;

    constexpr size_t kChunk = 256u << 10;
    constexpr size_t kChunks = 16;
    constexpr size_t kTotal = kChunk * kChunks;  // 4 MiB

    const std::string dir = basalt::platform::temp_dir();
    const std::string tag = std::to_string(static_cast<unsigned long long>(basalt::platform::now_us()));
    const std::string p_primary = dir + "/basalt_mdf_primary_" + tag + ".bin";
    const std::string p_mirror = dir + "/basalt_mdf_mirror_" + tag + ".bin";
    const std::string p_partial = dir + "/basalt_mdf_partial_" + tag + ".bin";
    const std::string p_section = dir + "/basalt_mdf_section_" + tag + ".bin";

    const std::vector<uint8_t> data = make_splitmix_bytes(kTotal, 42);
    CHECK(write_bytes(p_primary, data.data(), data.size()));
    CHECK(write_bytes(p_mirror, data.data(), data.size()));

    // Build a partial extent sidecar holding only even chunks [0, 2, 4, ..., 14] packed contiguously.
    std::vector<uint8_t> partial_bytes;
    std::vector<DriveExtent> partial_extents;
    partial_bytes.reserve(kTotal / 2);
    for (size_t c = 0; c < kChunks; c += 2) {
        const uint64_t logical_off = (uint64_t) c * kChunk;
        const uint64_t local_off = partial_bytes.size();
        partial_bytes.insert(partial_bytes.end(), data.begin() + (ptrdiff_t) logical_off,
                             data.begin() + (ptrdiff_t) (logical_off + kChunk));
        partial_extents.push_back(DriveExtent{logical_off, kChunk, local_off});
    }
    CHECK(write_bytes(p_partial, partial_bytes.data(), partial_bytes.size()));

    // 1. Single-drive passthrough
    {
        MultiDirectFile single;
        std::string err;
        CHECK(single.open_single(p_primary, err, 2, false));
        CHECK(single.is_open());
        CHECK(!single.is_multi());
        CHECK(single.drive_count() == 1);
        CHECK(single.size() == kTotal);

        uint8_t* buf = static_cast<uint8_t*>(DirectFile::alloc_aligned(kChunk));
        CHECK(buf != nullptr);
        CHECK(single.submit(kChunk * 3, buf, kChunk, 77, err));
        Completion c{};
        CHECK(single.wait(&c, 1, 5000) == 1);
        CHECK(c.ok && c.tag == 77 && c.bytes == kChunk);
        CHECK(std::memcmp(buf, data.data() + kChunk * 3, kChunk) == 0);
        DirectFile::free_aligned(buf);
        single.close();
    }

    // 2. Multi-drive full mirror + partial extent sidecar bit-exact parity
    {
        DriveSpec d0;
        d0.path = p_primary;
        d0.workers = 2;
        d0.full_coverage = true;

        DriveSpec d1;
        d1.path = p_mirror;
        d1.workers = 2;
        d1.full_coverage = true;

        DriveSpec d2;
        d2.path = p_partial;
        d2.workers = 2;
        d2.full_coverage = false;
        d2.extents = partial_extents;

        MultiDirectFile pool;
        std::string err;
        CHECK(pool.open({d0, d1, d2}, err));
        CHECK(pool.is_open());
        CHECK(pool.is_multi());
        CHECK(pool.drive_count() == 3);

        constexpr int kSlots = 8;
        std::vector<uint8_t*> bufs(kSlots, nullptr);
        for (int s = 0; s < kSlots; ++s) {
            bufs[s] = static_cast<uint8_t*>(DirectFile::alloc_aligned(kChunk));
            CHECK(bufs[s] != nullptr);
        }

        for (int round = 0; round < 4; ++round) {
            int in_flight = 0;
            size_t next_chunk = 0;
            size_t slot_chunk[kSlots] = {};
            for (int s = 0; s < kSlots && next_chunk < kChunks; ++s) {
                const size_t ch = next_chunk++;
                std::memset(bufs[s], 0xA5, kChunk);
                CHECK(pool.submit((uint64_t) ch * kChunk, bufs[s], kChunk, (uint64_t) s, err));
                slot_chunk[s] = ch;
                ++in_flight;
            }
            while (in_flight > 0) {
                Completion done[kSlots];
                const int n = pool.wait(done, kSlots, 5000);
                CHECK(n > 0);
                for (int i = 0; i < n; ++i) {
                    CHECK(done[i].ok && done[i].bytes == kChunk);
                    const int s = (int) done[i].tag;
                    const size_t ch = slot_chunk[s];
                    const uint64_t got_hash = fnv1a_pages(bufs[s], kChunk);
                    const uint64_t want_hash = fnv1a_pages(data.data() + ch * kChunk, kChunk);
                    CHECK(got_hash == want_hash);
                    CHECK(std::memcmp(bufs[s], data.data() + ch * kChunk, kChunk) == 0);
                    --in_flight;
                    if (next_chunk < kChunks) {
                        const size_t nch = next_chunk++;
                        std::memset(bufs[s], 0x5A, kChunk);
                        CHECK(pool.submit((uint64_t) nch * kChunk, bufs[s], kChunk, (uint64_t) s, err));
                        slot_chunk[s] = nch;
                        ++in_flight;
                    }
                }
            }
        }

        const auto st = pool.drive_stats();
        CHECK(st.size() == 3);
        uint64_t total_reads = 0, total_bytes = 0;
        for (const auto& ds : st) {
            total_reads += ds.reads;
            total_bytes += ds.bytes;
        }
        CHECK(total_reads == kChunks * 4);
        CHECK(total_bytes == total_reads * kChunk);
        // Every drive should have served work under JSWQ.
        CHECK(st[0].reads > 0 && st[1].reads > 0 && st[2].reads > 0);
        CHECK(pool.effective_bw_bps() >= 0.0);

        // Unaligned request refused cleanly
        CHECK(!pool.submit(123, bufs[0], kChunk, 1, err));
        CHECK(!pool.submit(0, bufs[0], 100, 1, err));

        // Wake delivers WAKE_TAG
        pool.wake();
        Completion w{};
        CHECK(pool.wait(&w, 1, 2000) == 1 && w.tag == MultiDirectFile::WAKE_TAG);

        for (uint8_t* b : bufs) DirectFile::free_aligned(b);
        pool.close();
    }

    // 3. Section-only secondary mirror: reads past section boundary must fall back to primary cleanly.
    {
        constexpr size_t kSecOff = kChunk * 2;
        constexpr size_t kSecLen = kChunk * 3 - 4096;  // intentionally ends 1 page short of chunk 5
        CHECK(write_bytes(p_section, data.data() + kSecOff, kSecLen));

        DriveSpec d0;
        d0.path = p_primary;
        d0.workers = 2;
        d0.full_coverage = true;

        DriveSpec d_sec;
        d_sec.path = p_section;
        d_sec.workers = 2;
        d_sec.full_coverage = true;
        d_sec.logical_base = kSecOff;
        d_sec.local_base = 0;
        d_sec.coverage_bytes = kSecLen;

        MultiDirectFile pool;
        std::string err;
        CHECK(pool.open({d0, d_sec}, err));

        uint8_t* buf = static_cast<uint8_t*>(DirectFile::alloc_aligned(kChunk));
        CHECK(buf != nullptr);
        // Straddles the end of the secondary section (covers [kChunk*4, kChunk*5) while secondary ends at kChunk*5 - 4096).
        CHECK(pool.submit(kChunk * 4, buf, kChunk, 99, err));
        Completion c{};
        CHECK(pool.wait(&c, 1, 5000) == 1);
        CHECK(c.ok && c.tag == 99 && c.bytes == kChunk);
        CHECK(std::memcmp(buf, data.data() + kChunk * 4, kChunk) == 0);
        // Inside section should work across both drives.
        CHECK(pool.submit(kChunk * 2, buf, kChunk, 100, err));
        CHECK(pool.wait(&c, 1, 5000) == 1);
        CHECK(c.ok && c.tag == 100 && c.bytes == kChunk);
        CHECK(std::memcmp(buf, data.data() + kChunk * 2, kChunk) == 0);
        DirectFile::free_aligned(buf);
        pool.close();
    }

    // 4. Error paths: missing file, unaligned extent, unsorted extents, out-of-bounds extent
    {
        MultiDirectFile bad;
        std::string err;
        DriveSpec missing;
        missing.path = dir + "/does_not_exist_mdf_" + tag + ".bin";
        CHECK(!bad.open({missing}, err));
        CHECK(!bad.is_open());

        DriveSpec d0;
        d0.path = p_primary;
        DriveSpec d_unaligned;
        d_unaligned.path = p_partial;
        d_unaligned.full_coverage = false;
        d_unaligned.extents = {DriveExtent{100, 4096, 0}};
        CHECK(!bad.open({d0, d_unaligned}, err));

        DriveSpec d_unsorted;
        d_unsorted.path = p_partial;
        d_unsorted.full_coverage = false;
        d_unsorted.extents = {DriveExtent{8192, 4096, 0}, DriveExtent{4096, 4096, 4096}};
        CHECK(!bad.open({d0, d_unsorted}, err));

        DriveSpec d_oob;
        d_oob.path = p_partial;
        d_oob.full_coverage = false;
        d_oob.extents = {DriveExtent{0, 4096, partial_bytes.size()}};
        CHECK(!bad.open({d0, d_oob}, err));
    }

    basalt::platform::remove_file(p_primary);
    basalt::platform::remove_file(p_mirror);
    basalt::platform::remove_file(p_partial);
    basalt::platform::remove_file(p_section);
}

void test_jswq_trailing_completion_no_spike() {
    using basalt::platform::JswqScheduler;
    JswqScheduler sched(1);
    constexpr uint32_t kMiB = 1u << 20;
    // Submit 4 MiB at t = 0; 3 MiB completes by t = 3000 us, and the trailing 1 MiB lands 50 us later
    // (draining the queue). That short tail must not cause an EMA spike.
    for (int i = 0; i < 4; ++i) sched.on_submit(0, kMiB, 0.0);
    sched.on_complete(0, kMiB, kMiB, 2500.0, true);
    sched.on_complete(0, kMiB, kMiB, 2750.0, true);
    sched.on_complete(0, kMiB, kMiB, 3000.0, true);
    const double bw_before = sched.stats(0).bw_bps;
    sched.on_complete(0, kMiB, kMiB, 3050.0, true);
    const double bw_after = sched.stats(0).bw_bps;
    CHECK(bw_before > 0.3e9 && bw_before < 2.0e9);
    CHECK(std::fabs(bw_after - bw_before) < 1.0);
    // Next burst after a long idle gap (t = 100 ms) carries the 50 us + 1 MiB without counting idle time.
    for (int i = 0; i < 4; ++i) sched.on_submit(0, kMiB, 100000.0);
    for (int i = 0; i < 4; ++i) sched.on_complete(0, kMiB, kMiB, 103000.0, true);
    const double bw_next = sched.stats(0).bw_bps;
    CHECK(bw_next > 0.3e9 && bw_next < 2.5e9);
}

}  // namespace

int main() {
    test_jswq_convergence();
    test_jswq_trailing_completion_no_spike();
    test_single_and_multi_file_parity();
    if (g_fail) return 1;
    std::printf("platform_multi_direct_file_test: ok\n");
    return 0;
}
