// Compact tensor slots. Compare the selected cells and retained FP32 scores against the full
// segmented scorer, then compare direct NVFP4 reads against admitting every selected page.
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "nvfp4_oracle.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace basalt::kernels;

void require(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}
void check(cudaError_t e) {
    require(e == cudaSuccess, cudaGetErrorString(e));
}

struct Workspace {
    std::vector<void*> device, host;
    template <class T> T* array(size_t n) {
        T* p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)));
        device.push_back(p);
        return p;
    }
    template <class T> T* mapped(size_t n) {
        T* p = nullptr;
        check(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
        host.push_back(p);
        return p;
    }
    ~Workspace() {
        for (auto* p : device) check(cudaFree(p));
        for (auto* p : host) check(cudaFreeHost(p));
    }
};
template <class T> void upload(T* dst, const T* src, size_t n) {
    check(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> read(const T* src, size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template <class Call> void time_call(const char* name, int repeats, double bytes, Call call) {
    if (!repeats) return;
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    call();
    check(cudaEventRecord(a));
    for (int i = 0; i < repeats; i++) call();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, a, b));
    const double us = 1000. * ms / repeats;
    std::printf("%s %.3f us, %.2f GB/s (logical input)\n", name, us, bytes / (1000 * us));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
}
struct Error {
    double abs = 0, rel = 0, worst_ref = 0, diff2 = 0, ref2 = 0;
    void add(double got, double ref) {
        require(std::isfinite(got), "non-finite result");
        abs = std::max(abs, std::abs(got - ref));
        const double ratio = std::abs(got - ref) / std::max(1e-12, std::abs(ref));
        if (ratio > rel) { worst_ref = ref; rel = ratio; }
        diff2 += (got - ref) * (got - ref);
        ref2 += ref * ref;
    }
};

constexpr int pages = 65536, pitch = pages + 2, frames = 5120, dim = 128, heads = 8, hd = 256, max_rows = 8;
constexpr int stride = 10 * kIndex12Bytes / sizeof(uint32_t);
struct Case {
    Workspace mem;
    QsaShapes s = qsa_real_shapes();
    QsaSegSlot slot{};
    QsaSegSlot* slots = mem.array<QsaSegSlot>(1);
    QsaSeg *rows = mem.array<QsaSeg>(max_rows), *segs = mem.array<QsaSeg>(max_rows);
    int cap = int(qsa_selection_capacity(s));
    int* steps = mem.array<int>(max_rows * kStepCount);
    int *ref = mem.array<int>(cap * max_rows), *got = mem.array<int>(cap * max_rows);
    float *q = mem.array<float>(max_rows * heads * hd), *scores = mem.array<float>(max_rows * pitch);
    float* expected = mem.array<float>(max_rows * pitch);
    std::mt19937 generator{314159};
    float random() { return float(int(generator() % 2049) - 1024) / 1024; }
    Case() {
        s.n_head = heads;
        s.n_head_kv = 1;
        auto& m = slot.map;
        m.n_blocks = pages;
        m.n_slots = frames;
        slot.page_table = m.page_table = mem.array<int>(pages);
        m.slot_stamp = mem.array<int>(frames);
        m.slot_block = mem.array<int>(frames);
        m.slot_ref = mem.array<int>(frames);
        m.miss_slot = mem.array<int>(frames);
        m.miss_block = mem.array<int>(frames);
        m.ctl = mem.array<int>(kKvCtlInts);
        slot.preview = mem.array<uint32_t>(stride * pitch);
        slot.preview_stride = stride;
        slot.pooled_stride = dim;
        slot.dead = mem.array<float>(dim);
        slot.max_cells = 4 * pages;
        check(cudaMemset(slot.dead, 0, dim * sizeof(float)));
        require(kv_stream_reset(m, nullptr), "initial reset");
    }
    QsaSegTable table(int n, int position) {
        std::vector<QsaSeg> r(n, {0, 0, n, 0}), g(n, {-1, 0, 0, 0});
        g[0] = r[0];
        upload(rows, r.data(), n);
        upload(segs, g.data(), n);
        std::vector<int> st(n * kStepCount);
        for (int j = 0; j < n; j++) qsa_step_fill(st.data() + j * kStepCount, position + j, s);
        upload(steps, st.data(), st.size());
        upload(slots, &slot, 1);
        return {slots, rows, segs, n, n, true};
    }
    void selection(int repeats) {
        auto* keys = mem.mapped<float>(pitch * dim);
        for (int i = 0; i < pitch * dim; i++) keys[i] = random();
        check(cudaHostGetDevicePointer(&slot.pooled, keys, 0));
        float* local = mem.array<float>(pitch * dim);
        upload(local, keys, pitch * dim);
        std::vector<float> queries(max_rows * 4 * dim);
        for (auto& v : queries) v = random();
        auto* end = slot.map.ctl + kIndex12End;
        auto pack = [&]() { qsa_pack_index12(local, pages - 5, slot.preview, stride, end, nullptr); };
        pack();
        time_call("pack", repeats, (pages - 5) * (512. + kIndex12Bytes), pack);
        require(read(end, 1)[0] == pages - 5, "incomplete preview");
        auto preview = read(slot.preview, stride * 512);
        Error packed, error;
        for (int b = 0; b < 512; b++) {
            const auto* row = preview.data() + b * stride;
            float m = 0;
            for (int i = 0; i < dim; i++) m = std::max(m, std::abs(keys[b * dim + i]));
            const float scale = m / 2047;
            for (int i = 0; i < dim; i++) {
                const int lane = i / 4;
                const unsigned low = (row[lane] >> (8 * (i % 4))) & 255u;
                const unsigned high = (row[32 + lane / 2] >> (4 * (i % 8))) & 15u;
                const int val = int(low | high << 8);
                packed.add(val < 2048 ? val : val - 4096, std::nearbyint(keys[b * dim + i] / scale));
            }
        }
        require(!packed.abs, "signed 12-bit packing");
        std::vector<int> stable;
        size_t checked = 0;
        for (int n : {1, 2, 3, 4, 7, 8}) {
            for (int tail = 0; tail < 4; tail++) {
                const int last = (pages - 1) * 4 + tail;
                const auto t = table(n, last + 1 - n);
                auto confirm = [&]() {
                    qsa_block_scores_seg(t, q, steps, n, pitch, s, expected, nullptr);
                    qsa_block_topk(expected, steps, n, pitch, cap, s, ref, nullptr);
                };
                auto select = [&]() {
                    qsa_index12_scores(t, q, steps, n, pitch, scores, got, nullptr);
                    qsa_block_topk(scores, steps, n, pitch, cap, s, got, nullptr);
                };
                upload(q, queries.data() + (max_rows - n) * 4 * dim, n * 4 * dim);
                confirm();
                select();
                const auto ids = read(got, cap * n), baseline = read(ref, cap * n), st = read(steps, kStepCount * n);
                const auto fast = read(scores, n * pitch), full = read(expected, n * pitch);
                for (int r = 0; r < n; r++) {
                    const int width = st[r * kStepCount + kStepWidth];
                    for (int i = 0; i < width; i++) {
                        const int cell = ids[r * cap + i];
                        require(cell == baseline[r * cap + i], "selected cell");
                        ++checked;
                        if (i && cell / 4 == ids[r * cap + i - 1] / 4) continue;
                        const int block = cell / 4;
                        const int off = r * pitch + block;
                        require(!std::memcmp(&fast[off], &full[off], sizeof(float)), "retained FP32 score");
                        if (block == st[r * kStepCount + kStepNBid]) continue;
                        double cpu = 0;
                        for (int h = 0; h < 4; h++) {
                            double dot = 0;
                            for (int d = 0; d < dim; d++)
                                dot += double(keys[block * dim + d]) * queries[((max_rows - n + r) * 4 + h) * dim + d];
                            cpu += std::max(0., dot);
                        }
                        error.add(fast[off], cpu);
                    }
                    if (tail == 3 && r == n - 1) {
                        std::vector<int> target(ids.begin() + r * cap, ids.begin() + r * cap + width);
                        if (stable.empty()) stable = target;
                        require(stable == target, "position-dependent selection");
                    }
                }
                if (n == 8 && tail == 3) {
                    time_call("host fp32 + top-k", repeats, pages * 512., confirm);
                    time_call("preview + rescore + top-k", repeats, pages * double(kIndex12Bytes), select);
                    // The ordinary layout also uses the full scorer, with its keys already on the device.
                    auto resident = slot;
                    resident.pooled = local;
                    upload(slots, &resident, 1);
                    time_call("resident fp32 + top-k", repeats, pages * 512., confirm);
                    confirm();
                    auto on_device = read(ref, n * cap);
                    for (int j = 0; j < n; ++j)
                        require(!std::memcmp(&on_device[j * cap], &ids[j * cap], st[j * kStepCount + kStepWidth] * sizeof(int)),
                                "resident FP32 selection");
                    upload(slots, &slot, 1);
                }
            }
        }
        require(error.abs < 1e-4, "selected score vs CPU");
        std::printf("selected %llu ids: GPU abs/rel 0/0, CPU score %.8g/%.8g, CPU pack %.8g/%.8g\n", (unsigned long long)checked,
                    error.abs, error.rel, packed.abs, packed.rel);
        // All scores tie. Reset must also invalidate the packed prefix.
        check(cudaMemset(q, 0, 4 * dim * sizeof(float)));
        auto t = table(1, 4 * pages - 1);
        qsa_index12_scores(t, q, steps, 1, pitch, scores, got, nullptr);
        qsa_block_topk(scores, steps, 1, pitch, cap, s, got, nullptr);
        const auto ids = read(got, 2048);
        for (int i = 0; i < 2048; i++) require(ids[i] == i, "tie order");
        require(kv_stream_reset(slot.map, nullptr) && read(end, 1)[0] == 0, "reset preview");
    }
    void attention(int repeats);
};
void Case::attention(int repeats) {
    constexpr int width = 2048, cells = 4 * pages, row = heads * hd;
    slot.kv_fp4 = true;
    auto* bytes = mem.mapped<uint8_t>(cells * 288);
    // Valid random scales and nibbles; each layer has one KV head on this rank.
    for (size_t i = 0; i < size_t(cells) * 288; i++) bytes[i] = uint8_t(i % 18 < 2 ? 36 + generator() % 8 : generator() % 256);
    check(cudaHostGetDevicePointer(&slot.host.k_q4, bytes, 0));
    slot.host.v_q4 = slot.host.k_q4 + cells * 144;
    slot.k_q4 = mem.array<uint8_t>(frames * 1152);
    slot.v_q4 = slot.k_q4 + frames * 576;
    float* scratch = mem.array<float>(max_rows * qsa_decode_attn_scratch_floats(cap, s));
    float* out = mem.array<float>(max_rows * row);
    std::vector<float> queries(row * max_rows);
    for (auto& v : queries) v = random();
    std::vector<int> cells_selected(max_rows * cap);
    // A common prefix needs admission. The rest includes unique and repeated pages.
    for (int r = 0; r < max_rows; r++)
        for (int b = 0; b < width / 4; b++) {
            const int page = b < 8 ? b : 100 * b + (r + int(generator() % 4)) * 3;
            for (int j = 0; j < 4; j++) cells_selected[r * cap + 4 * b + j] = page * 4 + j;
        }
    Error err;
    int direct = 0;
    std::vector<float> stable;
    for (int n : {1, 2, 4, 6, 8}) {
        auto t = table(n, cells - n);
        const auto* sel = cells_selected.data() + (max_rows - n) * cap;
        upload(got, sel, n * cap);
        upload(q, queries.data() + (max_rows - n) * row, n * row);
        std::vector<int> st(n * kStepCount);
        for (int r = 0; r < n; r++) qsa_step_fill(st.data() + r * kStepCount, cells - 1, s);
        upload(steps, st.data(), st.size());
        auto resolve = [&]() { kv_stream_resolve_seg(t, got, steps, cap, s, nullptr); };
        auto attend = [&]() { qsa_dec_attn_seg(q, t, 6, got, steps, cap, s, scratch, out, n, nullptr); };
        auto cold = [&]() {
            require(kv_stream_reset(slot.map, nullptr), "stream reset");
            resolve();
            attend();
        };
        t.compact = false;
        cold();
        auto baseline = read(out, n * row);
        if (n == max_rows) time_call("admit all, resolve + attention", repeats, n * width * 288., cold);
        t.compact = true;
        cold();
        const auto mixed = read(out, n * row);
        const auto map = read(slot.map.page_table, pages);
        const auto ctl = read(slot.map.ctl, kKvCtlInts);
        require(ctl[3] == 0 && ctl[10] == 0 && ctl[12] == 0, "resolve overflow");
        std::vector<int> seen(pages);
        for (int r = 0; r < n; r++)
            for (int i = 0; i < width; i += 4) ++seen[sel[r * cap + i] / 4];
        for (int p = 0; p < pages; p++) {
            require(map[p] >= -1 && map[p] < frames, "page table");
            if (seen[p] > 1 || (n == 1 && seen[p])) require(map[p] >= 0, "required admission");
            if (seen[p] && map[p] == -1) ++direct;
        }
        require(std::memcmp(baseline.data(), mixed.data(), n * row * sizeof(float)) == 0, "mixed attention");
        if (stable.empty()) stable = mixed;
        require(std::memcmp(stable.data(), mixed.data() + (n - 1) * row, row * sizeof(float)) == 0, "window-dependent attention");
        if (n == max_rows) {
            time_call("mixed, resolve + attention", repeats, n * width * 288., cold);
            time_call("mixed attention", repeats, n * width * 288., attend);
            for (int r = 0; r < n; r++) {
                std::vector<double> k(width * hd), v(width * hd);
                for (int i = 0; i < width; i++)
                    for (int d = 0; d < hd; d++) {
                        const int offset = sel[r * cap + i] * 144 + (d / 32) * 18;
                        block_q4_0 key{}, val{};
                        std::memcpy(&key, bytes + offset, 18);
                        std::memcpy(&val, bytes + cells * 144 + offset, 18);
                        k[i * hd + d] = nvfp4::value_of(key, d % 32);
                        v[i * hd + d] = nvfp4::value_of(val, d % 32);
                    }
                for (int h = 0; h < heads; h++) {
                    const int j = r * row + h * hd;
                    double sum = 0, acc[hd]{};
                    for (int i = 0; i < width; i++) {
                        double dot = 0;
                        for (int d = 0; d < hd; d++) dot += queries[j + d] * k[i * hd + d];
                        const double weight = std::exp(dot / std::sqrt(double(hd)));
                        sum += weight;
                        for (int d = 0; d < hd; d++) acc[d] += weight * v[i * hd + d];
                    }
                    for (int d = 0; d < hd; d++) err.add(mixed[j + d], acc[d] / sum);
                }
            }
        }
    }
    std::printf("direct pages %d: GPU abs/rel 0/0, CPU %.8g/%.8g\n", direct, err.abs, err.rel);
    const double l2 = std::sqrt(err.diff2 / err.ref2);
    std::printf("largest relative error at CPU %.9g, relative L2 %.9g\n", err.worst_ref, l2);
    require(direct > 0 && err.abs < 1e-4 && l2 < 2e-3, "direct coverage and attention vs CPU");
}
} // namespace
int main(int argc, char** argv) {
    namespace q4 = basalt::models::qwen4exp;
    q4::active_shape_index_ref() = q4::kA3bShape;
    const int repeats = argc > 1 ? std::atoi(argv[1]) : 0;
    Case test;
    test.selection(repeats);
    test.attention(repeats);
    return 0;
}
