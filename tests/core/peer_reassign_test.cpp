// A promoted expert keeps its slot reusable when the requested replacement cannot take it.  And a v8 mixed-rate
// pack's fill verifies the dealt expert against its own blob size.
#include "basalt/core/loader.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::core {
struct PeerReassignTestAccess {   // (the name PeerExperts befriends)
    static void corrupt_slot(PeerExperts& p, int32_t idx, int32_t slot) { p.res_[(size_t) idx] = slot; }
    static void null_event(PeerExperts& p, bool evict) {
        if (evict) p.evict_ev_ = nullptr; else p.refill_ev_ = nullptr;
    }
    static void push_evict(PeerExperts& p, int layer, int in, int out, int slot) {
        PeerExperts::Evict e;
        e.layer = layer; e.in = in; e.out = out; e.slot = slot; e.off = 0;
        p.evicting_.push_back(e);
    }
    static void push_pending(PeerExperts& p, int32_t idx, int32_t slot) { p.pending_.emplace_back(idx, slot); }
    static size_t evicting_count(const PeerExperts& p) { return p.evicting_.size(); }
    static size_t pending_count(const PeerExperts& p) { return p.pending_.size(); }
};
}  // namespace basalt::core

namespace {
using namespace basalt::core;
constexpr int dim = 256, layers = 2, experts = 5;

void check(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}

struct FixtureFile {
    std::filesystem::path path;
    explicit FixtureFile(std::string name = "basalt-peer-reassign-")
        : path(std::filesystem::temp_directory_path() /
               (name + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {}
    ~FixtureFile() { std::error_code e; std::filesystem::remove(path, e); }
};

void run(const FixtureFile& file, size_t bytes, bool exclusive) {
    std::string err;
    FileExpertSource src;
    check(src.open(FileRange(file.path.string()), layers, experts, err), err);
    ExpertCache primary;
    if (exclusive) {
        check(primary.open(1, layers, experts, (int64_t) bytes, err), err);
        src.set_spares(2);
        check(src.pin_cache_complement(primary, err, false, {{0, 0}, {0, 1}}, -1, 0), err);
    }
    PeerExperts peer;
    check(peer.prepare(1, src, layers, experts, dim, dim, err), err);
    check(peer.open_slots(std::vector<int64_t>(2, (int64_t) bytes), err), err);
    if (!exclusive) {
        check(peer.open_scratch(1, bytes, err), err);
        const int available = peer.scratch_free();
        // A nonempty copy from a null source is rejected at submission.
        check(!peer.fetch(2, nullptr, bytes), "published a rejected peer fetch");
        check(cudaGetLastError() == cudaSuccess, "peer fallback left a pending CUDA error");
        check(!peer.fetched(2) && peer.scratch_free() == available && peer.scratch_fits(bytes), "lost peer scratch");
        check(peer.run_fetched(err), err);
        check(peer.fetch(3, src.blob(0, 3), bytes) && peer.fetched(3), "could not reuse peer scratch");
    }
    check(peer.slot_stats().unaccounted == 2, "slots without an owner");
    for (int e = 0; e < 2; ++e) {
        peer.admit(0, e, e);
        peer.slot_in(e, src.blob(0, e), 0, bytes);
    }
    check(peer.read_wait(err), err);
    if (exclusive) peer.set_exclusive(&src);

    auto verify = [&](int a, int b) {
        const auto& r = peer.residency();
        const auto s = peer.slot_stats();
        check(s.allocated == 2 && s.mapped == 2 && s.in_flight == 0 && s.loaned == 0 && s.unaccounted == 0,
              "settled slot counts");
        check(r[a] >= 0 && r[b] >= 0 && r[a] != r[b] &&
              std::count_if(r.begin(), r.end(), [](int s) { return s >= 0; }) == 2, "lost or aliased peer slot");
        std::vector<uint8_t> read(bytes);
        for (int i : {a, b}) {
            peer.slot_out(r[i], read.data(), 0, bytes);
            check(peer.read_wait(err), err);
            check(std::all_of(read.begin(), read.end(), [i](uint8_t v) { return v == i + 1; }), "wrong slot bytes");
        }
    };
    auto move = [&](int in, int out, const uint8_t* blob) {
        check(peer.reassign(in / experts, in % experts, out / experts, out % experts, blob, err), err);
    };
    std::vector<int32_t> main(layers * experts, -1);
    std::vector<float> usage(layers * experts, 0);
    main[0] = 0;
    usage[0] = 100;
    usage[2] = 3;
    move(0, 1, src.blob(0, 1));         // already on the peer
    verify(0, 1);
    move(0, 2, nullptr);                // no source for the proposed handoff
    verify(0, 1);
    move(4, 2, src.blob(0, 2));          // the promotion source has no peer mapping
    check(peer.adapt(usage.data(), main.data(), 1, err), err);
    if (exclusive) {
        const auto eviction = peer.slot_stats();
        check(eviction.mapped == 2 && eviction.in_flight == 1 && eviction.unaccounted == 0,
              "an evicting slot is still mapped and should count once");
        check(!src.has_resident(0, 0), "victim already had a RAM home");
        move(1, 2, src.blob(0, 2));     // another slot wants the pending eviction's destination
        move(0, 3, src.blob(0, 3));     // eviction still owns this victim, its D2H must finish
    }
    peer.apply_pending(true);
    verify(2, 1);
    if (exclusive) {
        check(src.has_resident(0, 0) && !src.has_resident(0, 2), "exclusive RAM ownership");
        check(src.blob(0, 0)[0] == 1, "exclusive eviction lost the old bytes");
    }

    move(2, 3, src.blob(0, 3));        // a normal promotion queues its replacement
    const auto refilling = peer.slot_stats();
    check(refilling.allocated == 2 && refilling.mapped == 1 && refilling.in_flight == 1 && refilling.unaccounted == 0,
          "refill ownership counts");
    move(1, 3, src.blob(0, 3));        // the same destination cannot own two slots
    peer.apply_pending(true);
    verify(1, 3);
    const auto skips = peer.slot_stats().skipped_refills;
    check(skips.no_source_mapping == 1 && skips.destination_mapped == 1 && skips.missing_host_copy == 1 &&
          skips.destination_in_flight == (exclusive ? 2 : 1) && skips.source_in_flight == (exclusive ? 1 : 0),
          "promotion refill skip counts");
    if (!exclusive) {
        move(1, experts, src.blob(1, 0));   // equal-sized slots may move across layers
        peer.apply_pending(true);
        verify(experts, 3);
        std::vector<std::pair<int32_t, int32_t>> lent;
        check(peer.lend(0, lent, err), err);
        const auto borrowed = peer.slot_stats();
        check(borrowed.allocated == 2 && borrowed.mapped == 0 && borrowed.loaned == 2 && borrowed.unaccounted == 0,
              "loaned slot counts");
        check(peer.give_back(lent, err), err);
        check(peer.slot_stats().loaned == 2, "loan remains until refill lands");
        check(peer.give_back_wait(lent, err), err);
        verify(experts, 3);
    }
}

// Lent slots come back whole from both places an expert can be: the RAM copy and the file.  Those only the file holds are
// read by the loader, never through the mapping.
void run_give_back(const FixtureFile& file, size_t bytes) {
    std::string err;
    FileExpertSource src;
    check(src.open(FileRange(file.path.string()), layers, experts, err), err);
    ExpertCache primary;
    check(primary.open(1, layers, experts, (int64_t) bytes, err), err);
    check(src.pin_cache_complement(primary, err, false, {{0, 0}, {0, 1}}, -1, 0), err);   // these two get no RAM copy
    check(!src.has_resident(0, 0) && !src.has_resident(0, 1) && src.has_resident(0, 2), "which experts the RAM copy backs");
    PeerExperts peer;
    check(peer.prepare(1, src, layers, experts, dim, dim, err), err);
    check(peer.open_slots(std::vector<int64_t>(3, (int64_t) bytes), err), err);
    for (int e = 0; e < 3; ++e) peer.admit(0, e, e);
    std::vector<std::pair<int32_t, int32_t>> lent;
    check(peer.lend(0, lent, err), err);
    check(lent.size() == 3, "every slot is lent");
    const std::vector<uint8_t> stage(bytes, 0xee);
    for (int s = 0; s < 3; ++s) peer.slot_in(s, stage.data(), 0, bytes);   // the borrower writes over them
    check(peer.read_wait(err), err);
    const int64_t mapped = src.file_reads(), ram = src.ram_reads();
    check(peer.give_back(lent, err), err);
    check(peer.give_back_wait(lent, err), err);
    check(src.file_reads() == mapped, "a lent expert was read through the mapping");
    check(src.ram_reads() == ram + 1, "the expert with a RAM copy comes from it");
    check(lent.empty() && peer.slot_stats().loaned == 0 && peer.slot_stats().mapped == 3, "the loan is settled");
    std::vector<uint8_t> read(bytes);
    for (int e = 0; e < 3; ++e) {
        check(peer.residency()[(size_t) e] == e, "a lent expert came back to another slot");
        peer.slot_out(e, read.data(), 0, bytes);
        check(peer.read_wait(err), err);
        check(std::all_of(read.begin(), read.end(), [e](uint8_t v) { return v == e + 1; }), "wrong bytes after the loan");
    }
}

// A v8 mixed-rate pack: fill copies each expert's own blob_size bytes into its slot, and verify_fill must compare
// exactly those - comparing the layer's widest blob instead reads past the packed blob into the next expert's bytes,
// which the slot's zero padding never matches.  The first pair here is the narrow expert verify_fill checks.
void run_v8_mixed(const std::filesystem::path& path, uint64_t wide, uint64_t narrow) {
    std::string err;
    FileExpertSource src;
    const bool opened = src.open(FileRange(path.string()), layers, experts, err);
    check(opened, err);
    PeerExperts peer;
    const bool prepared = peer.prepare(1, src, layers, experts, dim, dim, err);
    check(prepared, err);
    LoadPlan plan;
    const std::vector<std::pair<int32_t, int32_t>> pick{{0, 1}, {0, 0}, {1, 4}};
    const bool filled = peer.fill(pick, plan, err);
    check(filled, err);
    Loader loader;
    const bool ran = loader.run(plan, err);
    check(ran, err);
    const bool verified = peer.verify_fill(err);
    check(verified, "v8 mixed-rate verify_fill of the narrow first expert: " + err);
    const auto& r = peer.residency();
    auto expect = [&](int64_t l, int64_t e, uint8_t value, uint64_t bytes) {
        const int32_t slot = r[(size_t) (l * experts + e)];
        check(slot >= 0, "a picked expert is not resident");
        std::vector<uint8_t> read((size_t) bytes);
        peer.slot_out(slot, read.data(), 0, bytes);
        const bool waited = peer.read_wait(err);
        check(waited, err);
        check(std::all_of(read.begin(), read.end(), [value](uint8_t v) { return v == value; }),
              "a v8 expert's slot does not hold its blob");
    };
    expect(0, 1, 2, narrow);
    expect(0, 0, 1, wide);
    expect(1, 4, 10, wide);
}
}

// The first copy of adapt failing must publish nothing: the victim's slot is corrupted to an unmapped one, so
// device_slot returns null and the evict copy is rejected at submission.  The failed sync of issue_pending /
// apply_pending must likewise leave the pending work untouched.
void run_fail(const FixtureFile& file, size_t bytes) {
    std::string err;
    FileExpertSource src;
    check(src.open(FileRange(file.path.string()), layers, experts, err), err);
    ExpertCache primary;
    check(primary.open(1, layers, experts, (int64_t) bytes, err), err);
    src.set_spares(2);
    check(src.pin_cache_complement(primary, err, false, {{0, 0}, {0, 1}}, -1, 0), err);
    PeerExperts peer;
    check(peer.prepare(1, src, layers, experts, dim, dim, err), err);
    check(peer.open_slots(std::vector<int64_t>(2, (int64_t) bytes), err), err);
    for (int e = 0; e < 2; ++e) {
        peer.admit(0, e, e);
        peer.slot_in(e, src.blob(0, e), 0, bytes);
    }
    check(peer.read_wait(err), err);
    peer.set_exclusive(&src);

    std::vector<int32_t> main(layers * experts, -1);
    std::vector<float> usage(layers * experts, 0);
    main[0] = 0;
    usage[0] = 100;
    usage[2] = 3;
    check(peer.reassign(0, 0, 0, 1, src.blob(0, 1), err), err);
    check(peer.reassign(0, 0, 0, 2, nullptr, err), err);
    check(peer.reassign(0, 4, 0, 2, src.blob(0, 2), err), err);
    PeerReassignTestAccess::corrupt_slot(peer, 0, 999);   // expert 0's slot maps to no device memory
    check(!peer.adapt(usage.data(), main.data(), 1, err), "adapt with a failing first copy reported success");
    check(peer.incoming().empty(), "a failed adapt published a pending or evicting entry");
    check(peer.residency()[0] == 999, "a failed adapt moved the victim's residency");
    // issue_pending on a failed evict sync is not ready and keeps the evicting work
    PeerReassignTestAccess::null_event(peer, /*evict=*/true);
    PeerReassignTestAccess::push_evict(peer, 0, 2, 0, 0);
    check(!peer.issue_pending(true), "issue_pending applied a failed evict sync");
    check(PeerReassignTestAccess::evicting_count(peer) == 1, "issue_pending dropped an unissued evict");
    // apply_pending on a failed refill sync is not ready and keeps the pending work
    PeerReassignTestAccess::null_event(peer, /*evict=*/false);
    PeerReassignTestAccess::push_pending(peer, 2, 0);
    peer.apply_pending(true);
    check(PeerReassignTestAccess::pending_count(peer) == 1, "apply_pending applied a failed refill sync");
    check(peer.residency()[2] == -1, "apply_pending published a pending entry");
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 77;
    try {
        using namespace basalt::kernels::cpu;
        NativeFmt fmt;
        std::string err;
        check(native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, dim, dim, fmt, err), err);
        std::string layout;
        FixtureFile file;
        std::ofstream out(file.path, std::ios::binary);
        for (int l = 0; l < layers; ++l) {
            layout += std::to_string(l) + " " + std::to_string(GGML_TYPE_Q4_K) + " " + std::to_string(GGML_TYPE_Q4_K) +
                      " " + std::to_string(l * experts * fmt.bytes) + " " + std::to_string(fmt.bytes) + "\n";
            for (int e = 0; e < experts; ++e) {
                std::vector<char> data(fmt.bytes, (char) (l * experts + e + 1));
                out.write(data.data(), (std::streamsize) data.size());
            }
        }
        out.close();
        check((bool) out, "write expert fixture");
        check(expert_layout_load_text(layout, layers, experts, err, dim, dim), err);
        run(file, fmt.bytes, false);
        run(file, fmt.bytes, true);
        run_fail(file, fmt.bytes);
        run_give_back(file, fmt.bytes);
        std::puts("peer promotion, refill, loans, slot bytes and exclusive RAM ownership passed");
        {   // the v8 mixed rates: layer 0 per-expert (wide and narrow alternating), layer 1 uniform
            const uint64_t w = fmt.bytes, nn = fmt.bytes / 2;
            const uint64_t l0 = 3 * w + 2 * nn, total = l0 + (uint64_t) experts * w;
            FixtureFile v8file("basalt-peer-reassign-v8-");
            std::ofstream v8out(v8file.path, std::ios::binary);
            for (int l = 0; l < layers; ++l)
                for (int e = 0; e < experts; ++e) {
                    const uint64_t b = l == 0 && e % 2 == 1 ? nn : w;
                    const std::vector<char> data((size_t) b, (char) (l * experts + e + 1));
                    v8out.write(data.data(), (std::streamsize) data.size());
                }
            v8out.close();
            check((bool) v8out, "write the v8 expert fixture");
            const std::string q = std::to_string(GGML_TYPE_Q4_K);
            const std::string narrow = std::to_string(42);   // Q2_0: its blocks make nn = w / 2 at this geometry
            std::string v8layout = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " +
                                   std::to_string(experts) + ", total " + std::to_string(total) + ")\n" +
                                   "0 " + q + " " + q + " 0 " + std::to_string(w) + " " + q + "\n" +
                                   "1 " + q + " " + q + " " + std::to_string(l0) + " " + std::to_string(w) + " " + q + "\n";
            for (int e = 0; e < experts; ++e) {
                const bool narrow_e = e % 2 == 1;
                const std::string t = narrow_e ? narrow : q;
                v8layout += "e 0 " + std::to_string(e) + " " + t + " " + t + " " + t + " " +
                            std::to_string(narrow_e ? nn : w) + "\n";
            }
            check(expert_layout_load_text(v8layout, layers, experts, err, dim, dim), err);
            run_v8_mixed(v8file.path, w, nn);
        }
        std::puts("v8 mixed-rate fill verifies the dealt expert against its own blob size");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "peer_reassign_test: %s\n", e.what());
        return 1;
    }
    return 0;
}
