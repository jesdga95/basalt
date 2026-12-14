// tests/core/conversation_snapshot_ring.cpp - ring-over-buffer reads, the image KV reader and
// grouped elastic streams.
#include "conversation_snapshot_test.hpp"

// A buffer whose last pages are kept apart in a ring (a draft store over the working state): every read gives the
// ring's bytes for those pages and the buffer's for the rest, whatever the read's bounds.
void ring_pages() {
    constexpr uint64_t kPageBytes = 96;
    constexpr int64_t kPages = 20, kRing = 6;
    std::vector<uint8_t> flat((size_t) (kPages * kPageBytes));
    for (size_t i = 0; i < flat.size(); ++i) flat[i] = (uint8_t) (i * 7 + 1);
    void *base_dev = nullptr, *ring_dev = nullptr;
    cuda_check(cudaMalloc(&base_dev, flat.size()));
    cuda_check(cudaMalloc(&ring_dev, (size_t) (kRing * kPageBytes)));
    cuda_check(cudaMemcpy(base_dev, flat.data(), flat.size(), cudaMemcpyHostToDevice));
    const uint8_t* base_p = static_cast<const uint8_t*>(base_dev);
    for (const auto& [first, last] : std::vector<std::pair<int64_t, int64_t>>{{11, 17}, {14, 20}, {0, 6}, {3, 5},
                                                                               {9, 9}, {16, 22}}) {
        std::vector<uint8_t> ring((size_t) (kRing * kPageBytes), 0xEE), want = flat;
        for (int64_t p = first; p < last; ++p)
            for (uint64_t w = 0; w < kPageBytes; ++w) {
                const uint8_t v = (uint8_t) (p * 31 + w * 3 + 5);
                ring[(size_t) ((uint64_t) (p % kRing) * kPageBytes + w)] = v;
                if (p < kPages) want[(size_t) ((uint64_t) p * kPageBytes + w)] = v;
            }
        cuda_check(cudaMemcpy(ring_dev, ring.data(), ring.size(), cudaMemcpyHostToDevice));
        int base_reads = 0;
        ConversationBytes base;
        base.size = flat.size();
        base.read = [&, base_p](uint64_t o, uint8_t* d, uint64_t n) {
            ++base_reads;
            return cudaMemcpy(d, base_p + o, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        const ConversationBytes over = conversation_bytes_over_ring(base, ring_dev, kPageBytes, kPageBytes, kRing, first, last);
        check(over.size == flat.size(), "a ring's pages leave the buffer's size");
        for (uint64_t step : {(uint64_t) flat.size(), (uint64_t) 1, (uint64_t) 37, kPageBytes, kPageBytes * kRing + 11}) {
            std::vector<uint8_t> got(flat.size(), 0);
            bool ok = true;
            for (uint64_t o = 0; o < got.size(); o += step)
                ok = ok && over.read(o, got.data() + o, std::min<uint64_t>(step, got.size() - o));
            check(ok && got == want, "a store's ring pages read over the working state's");
        }
        base_reads = 0;
        if (last > first && last <= kPages) {
            std::vector<uint8_t> got((size_t) ((last - first) * kPageBytes));
            check(over.read((uint64_t) first * kPageBytes, got.data(), got.size()) && base_reads == 0 &&
                  std::equal(got.begin(), got.end(), want.begin() + (std::ptrdiff_t) (first * kPageBytes)),
                  "pages the ring holds are read from it alone");
        }
    }
    cuda_check(cudaFree(base_dev));
    cuda_check(cudaFree(ring_dev));
}

// A session of a server on one GPU (elastic KV): its layers' pool arrays share one range, each array's pages page_mul
// pages apart. Read as a source, every layer gives what a save copies; restored from K/V left in files, every layer
// gets back what was saved and no layer's pages land in another's.
void grouped_streams(bool int8) {
    const ModelGeometry g;
    const int64_t K = 10, cells = 2600, upto = 2302;
    std::string err;
    qsa_set_kv_int8(int8);
    qsa_set_kv_elastic(4096);
    SessionState ss;
    void* sb = nullptr;
    cuda_check(cudaMalloc(&sb, session_bytes(g, cells, K)));
    check(session_init(g, cells, K, sb, ss) > 0, "an elastic session");
    qsa_set_kv_elastic(0);
    qsa_set_kv_int8(false);
    const QsaState& primary = ss.qsa_states[ss.qsa_primary()];
    check(primary.kv_group != nullptr && primary.page_mul > 1, "its layers' pages share one range");
    std::vector<ConversationKvTarget> targets;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) targets.push_back({&ss.qsa_states[ss.qsa_ord0 + j], true});
    std::mt19937_64 rng(11);
    // every layer's K/V made new bytes through the whole-image restore; what a save gives back then
    const auto scramble = [&] {
        std::vector<ConversationKv> saved(targets.size());
        for (size_t j = 0; j < targets.size(); ++j) {
            ConversationKv image;
            check(conversation_kv_save(image, *targets[j].state, g, upto, true, err), "save a layer");
            for (ConversationBuffer* b : {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled})
                b->visit(0, b->size(), [&](uint8_t* p, size_t n, size_t) {
                    for (size_t x = 0; x < n; ++x) p[x] = (uint8_t) rng();
                    return true;
                });
            check(conversation_kv_restore(image, *targets[j].state, g, upto, true, err), "restore a layer");
        }
        cuda_check(cudaDeviceSynchronize());
        for (size_t j = 0; j < targets.size(); ++j)
            check(conversation_kv_save(saved[j], *targets[j].state, g, upto, true, err), "save it back");
        return saved;
    };
    const std::vector<ConversationKv> a = scramble();
    for (size_t j = 0; j < targets.size(); ++j) {
        ConversationKvSource src;
        check(conversation_kv_source(src, *targets[j].state, g, upto, true, err), "a layer as a source");
        const ConversationBuffer* want[5] = {&a[j].k, &a[j].v, &a[j].k_scale, &a[j].v_scale, &a[j].pooled};
        for (size_t i = 0; i < 5; ++i) {
            std::vector<uint8_t> got(src.parts[i].size), expected(want[i]->size());
            bool ok = got.size() == expected.size() && want[i]->read(expected.data(), 0, expected.size());
            for (uint64_t o = 0, step = 65543; ok && o < got.size(); o += step)
                ok = src.parts[i].read(o, got.data() + o, std::min<uint64_t>(step, got.size() - o));
            check(ok && got == expected, "a grouped layer read as a source gives what a save copies");
        }
    }
    (void) scramble();
    ImageKvRead kv(a);
    check(conversation_kv_restore(kv, targets, g, upto, err), "restore every layer from K/V left in files");
    for (size_t j = 0; j < targets.size(); ++j) {
        ConversationKv back;
        check(conversation_kv_save(back, *targets[j].state, g, upto, true, err) && equal(back, a[j]),
              "each grouped layer restored from the files holds its own pages");
    }
    session_release(ss);
    cuda_check(cudaFree(sb));
}


