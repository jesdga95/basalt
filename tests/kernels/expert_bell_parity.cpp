// tests/kernels/expert_bell_parity.cpp - the hand-off of the routed-expert pairs off the card (moe_ring, moe_merge) with a
// host thread in the CPU's place.  Every ticket: its number, layer and row count, the choices and the experts' inputs the
// host reads, and the rows the card takes back, all bitwise against a reference built on the host.  Windows without a pair
// off the card (nothing rings), with some and with every pair off it, one after another on one stream: plain launches,
// programmatic dependent launches and a replayed graph.  Then a ticket counter that wraps and a hand-off that is aborted.
// The host poisons the mapped buffers after each ticket, so a value left from an earlier one cannot pass.
//   expert_bell_parity [--bench]      --bench adds the microbench.  Exit 77 without a GPU.
#include "basalt/kernels/expert_bell.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::kernels;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kExperts = 256;
constexpr int32_t kNoId = 0x5a5a5a5a;           // a choice no ring wrote
constexpr uint32_t kNoFloat = 0x7fc0dead;       // an input or output nobody wrote
constexpr std::chrono::seconds kStall{10};      // a wait this long on either end is a lost ticket
std::mt19937 rng(11);
int fails = 0;

void ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T> T* device(size_t n) {
    T* d = nullptr;
    ok(cudaMalloc(&d, n * sizeof(T)), "cudaMalloc");
    return d;
}
template <class T> T* device(const std::vector<T>& h) {
    T* d = device<T>(h.size());
    ok(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <class T> T* mapped(size_t n, T** dev) {
    T* h = nullptr;
    ok(cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    ok(cudaHostGetDevicePointer((void**) dev, h, 0), "cudaHostGetDevicePointer");
    return h;
}
void poison(float* p, size_t n) { std::fill_n(reinterpret_cast<uint32_t*>(p), n, kNoFloat); }
size_t differ(const float* a, const float* b, size_t n) {
    if (!std::memcmp(a, b, n * sizeof(float))) return 0;
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, sizeof(float)) != 0;
    return d;
}
uint32_t next_ticket(uint32_t t) { return t + 1 ? t + 1 : 1; }

// The host's stand-in for expert e of a layer: one weight per expert, so a wrong id or layer gives a wrong row.
float expert_weight(int layer, int e) { return 1.f + (float) (layer * kExperts + e) / 65536.f; }

struct Geometry {
    int width, k;
    bool weighted;       // the ring scales the inputs by a row of weights
};

enum class Off { OnCard, NoChoice, Pairs, Rows, LastPair, Gaps, All };
constexpr Off kKinds[] = {Off::OnCard, Off::NoChoice, Off::Pairs, Off::Rows, Off::LastPair, Off::Gaps, Off::All};

struct Window {
    int layer = 0, rows = 0;
    std::vector<int32_t> ids;
    std::vector<unsigned long long> tab;
    std::vector<float> x;             // [rows][width] what the host must read
    std::vector<float> card, out;     // [rows * k][width] the rows before the merge, and after it
    uint32_t off_rows = 0;            // the rows with a pair off the card
    int32_t* d_ids = nullptr;
    unsigned long long* d_tab = nullptr;
    float *d_x = nullptr, *d_card = nullptr, *d_out = nullptr;

    bool off(int p) const { return ids[(size_t) p] >= 0 && !tab[(size_t) ids[(size_t) p]]; }
    void free() const {
        for (void* p : {(void*) d_ids, (void*) d_tab, (void*) d_x, (void*) d_card, (void*) d_out}) cudaFree(p);
    }
};

Window make_window(const Geometry& g, Off kind, int rows, int layer, const std::vector<float>& w) {
    std::normal_distribution<float> nd(0.f, 1.f);
    Window v;
    v.layer = layer;
    v.rows = rows;
    const int n = rows * g.k;
    // an address on the card, whose low word may be zero
    const auto at = [](int e) { return (unsigned long long) (e + 1) << (e % 2 ? 32 : 12); };
    v.tab.assign(kExperts, 0);
    for (int e = 0; e < kExperts; ++e) {
        const bool on = kind == Off::OnCard || kind == Off::LastPair || (kind == Off::Rows && e < kExperts / 2) ||
                        ((kind == Off::Pairs || kind == Off::Gaps) && rng() % 2);
        if (on) v.tab[(size_t) e] = at(e);
    }
    std::vector<int32_t> all(kExperts);
    for (int e = 0; e < kExperts; ++e) all[(size_t) e] = e;
    for (int r = 0; r < rows; ++r) {   // k different experts a row; Off::Rows: the even rows' are all off the card
        const int half = kind == Off::Rows ? kExperts / 2 : 0;
        const auto lo = all.begin() + (half && r % 2 == 0 ? half : 0), hi = half && r % 2 ? all.begin() + half : all.end();
        std::vector<int32_t> pool(lo, hi);
        std::shuffle(pool.begin(), pool.end(), rng);
        v.ids.insert(v.ids.end(), pool.begin(), pool.begin() + g.k);
    }
    if (kind == Off::NoChoice) {
        std::fill(v.ids.begin(), v.ids.end(), -1);
        std::fill(v.tab.begin(), v.tab.end(), 0);
    }
    if (kind == Off::Gaps)
        for (int32_t& e : v.ids)
            if (rng() % 4 == 0) e = -1;
    if (kind == Off::LastPair) {   // an expert no other pair chose
        int e = 0;
        while (std::find(v.ids.begin(), v.ids.end(), e) != v.ids.end()) ++e;
        v.ids.back() = e;
        v.tab[(size_t) e] = 0;
    }
    std::vector<float> xr((size_t) rows * g.width);
    for (float& f : xr) f = nd(rng);
    v.x = xr;
    if (g.weighted)
        for (size_t i = 0; i < v.x.size(); ++i) v.x[i] = xr[i] * w[i % (size_t) g.width];
    v.card.resize((size_t) n * g.width);
    for (float& f : v.card) f = nd(rng);
    v.out = v.card;
    for (int p = 0; p < n; ++p) {
        if (!v.off(p)) continue;
        v.off_rows |= 1u << (p / g.k);
        const float a = expert_weight(layer, v.ids[(size_t) p]);
        for (int c = 0; c < g.width; ++c) v.out[(size_t) p * g.width + c] = v.x[(size_t) (p / g.k) * g.width + c] * a;
    }
    v.d_ids = device(v.ids);
    v.d_tab = device(v.tab);
    v.d_x = device(xr);
    v.d_card = device(v.card);
    v.d_out = device(v.card);
    return v;
}

// The mapped buffers and the bell of one geometry, and the device's ticket counter.
struct Bell {
    Geometry g;
    MoeBell *bell, *d_bell;
    float *x_m, *d_x_m, *rows_m, *d_rows_m;
    int32_t *ids_m, *d_ids_m;
    uint32_t* seq = device<uint32_t>(1);
    float* w = nullptr;

    Bell(const Geometry& geo, const std::vector<float>& weights) : g(geo) {
        bell = mapped<MoeBell>(1, &d_bell);
        x_m = mapped<float>((size_t) kBellRows * g.width, &d_x_m);
        ids_m = mapped<int32_t>(kBellPairs, &d_ids_m);
        rows_m = mapped<float>((size_t) kBellPairs * g.width, &d_rows_m);
        if (g.weighted) w = device(weights);
        reset(0);
    }
    ~Bell() {
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) rows_m}) cudaFreeHost(p);
        cudaFree(seq);
        if (w) cudaFree(w);
    }
    Bell(const Bell&) = delete;
    Bell& operator=(const Bell&) = delete;

    void clear() const {
        std::fill_n(ids_m, kBellPairs, kNoId);
        poison(x_m, (size_t) kBellRows * g.width);
    }
    void reset(uint32_t ticket) const {
        *bell = MoeBell{};
        clear();
        poison(rows_m, (size_t) kBellPairs * g.width);
        ok(cudaMemcpy(seq, &ticket, sizeof ticket, cudaMemcpyHostToDevice), "ticket counter");
    }
    uint32_t ticket() const {
        uint32_t t = 0;
        ok(cudaMemcpy(&t, seq, sizeof t, cudaMemcpyDeviceToHost), "ticket counter");
        return t;
    }
    void ring(const Window& v, cudaStream_t s) const {
        moe_ring(v.d_ids, v.rows, g.k, v.d_tab, v.d_x, w, g.width, v.layer, d_x_m, d_ids_m, d_bell, seq, s);
    }
    void merge(const Window& v, cudaStream_t s) const {
        moe_merge(v.d_ids, v.rows, g.k, v.d_tab, d_rows_m, v.d_out, g.width, d_bell, seq, s);
    }
    void abort() const { std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release); }
    bool untouched() const {
        for (int i = 0; i < kBellPairs; ++i)
            if (ids_m[i] != kNoId) return false;
        for (size_t i = 0; i < (size_t) kBellRows * g.width; ++i)
            if (std::memcmp(x_m + i, &kNoFloat, sizeof kNoFloat)) return false;
        return bell->ring == 0 && bell->ticket == 0 && bell->done == 0;
    }
};

struct Seen {
    size_t tickets = 0, pairs = 0, bad_word = 0, bad_ids = 0, bad_inputs = 0, bad_rows = 0;
    bool timeout = false;
    bool good() const { return !bad_word && !bad_ids && !bad_inputs && !bad_rows && !timeout; }
};

// Waits for the stream; a merge still waiting after kStall is released through the bell, and false says so.
bool drained(const Bell& b, cudaStream_t s) {
    const auto deadline = Clock::now() + kStall;
    cudaError_t e;
    while ((e = cudaStreamQuery(s)) == cudaErrorNotReady && Clock::now() < deadline) std::this_thread::yield();
    if (e != cudaErrorNotReady) {
        ok(e, "stream");
        return true;
    }
    b.abort();
    ok(cudaStreamSynchronize(s), "stream");
    return false;
}

// The CPU's end: takes the tickets of `expect` in order, checks what each handed over and answers it.
void serve(const Bell& b, const std::vector<const Window*>& expect, uint32_t ticket, Seen& seen) {
    std::atomic_ref<uint32_t> ring(b.bell->ring), number(b.bell->ticket), done(b.bell->done);
    const Geometry& g = b.g;
    for (const Window* v : expect) {
        ticket = next_ticket(ticket);
        uint32_t word = 0;
        const auto deadline = Clock::now() + kStall;
        while (!(word = ring.load(std::memory_order_acquire))) {
            if (Clock::now() < deadline) continue;
            seen.timeout = true;
            b.abort();
            return;
        }
        const uint32_t got = number.load(std::memory_order_relaxed);
        ring.store(0, std::memory_order_relaxed);
        seen.bad_word += got != ticket || word != (1u | (uint32_t) v->layer << 8 | (uint32_t) v->rows << 16);
        const int n = v->rows * g.k;
        for (int p = 0; p < kBellPairs; ++p) seen.bad_ids += b.ids_m[p] != (p < n ? v->ids[(size_t) p] : kNoId);
        for (int r = 0; r < kBellRows; ++r) {   // a row without a pair off the card is not handed over
            const float* x = b.x_m + (size_t) r * g.width;
            if (v->off_rows >> r & 1) seen.bad_inputs += differ(x, v->x.data() + (size_t) r * g.width, (size_t) g.width);
            else
                for (int c = 0; c < g.width; ++c) seen.bad_inputs += std::memcmp(x + c, &kNoFloat, sizeof kNoFloat) != 0;
        }
        // the answer from what the host read, not from the reference
        poison(b.rows_m, (size_t) kBellPairs * g.width);
        const int layer = (int) (word >> 8 & 0xffu);
        for (int p = 0; p < n; ++p) {
            const int e = b.ids_m[p];
            if (e < 0 || e >= kExperts || v->tab[(size_t) e]) continue;
            const float a = expert_weight(layer, e);
            const float* x = b.x_m + (size_t) (p / g.k) * g.width;
            for (int c = 0; c < g.width; ++c) b.rows_m[(size_t) p * g.width + c] = x[c] * a;
            ++seen.pairs;
        }
        b.clear();
        if (++seen.tickets % 16 == 0) std::this_thread::sleep_for(std::chrono::microseconds(200));   // the merge waits
        done.store(got, std::memory_order_release);
    }
}

enum class Launch { Plain, Pdl, Graph };

// `laps` passes over the windows, each in one go on the stream, in an order of its own (a graph keeps its order).
void run(const Bell& b, std::vector<Window>& windows, Launch how, int laps, uint32_t ticket0, cudaStream_t s) {
    std::vector<Window*> order;
    for (Window& v : windows) order.push_back(&v);
    const auto launch = [&] {
        for (const Window* v : order)
            ok(cudaMemcpyAsync(v->d_out, v->d_card, v->card.size() * sizeof(float), cudaMemcpyDeviceToDevice, s), "card's rows");
        PdlScope pdl(how != Launch::Plain, true);   // the first ring follows a copy, the others the merge before
        for (const Window* v : order) {
            b.ring(*v, s);
            b.merge(*v, s);
        }
    };
    std::shuffle(order.begin(), order.end(), rng);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (how == Launch::Graph) {
        ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "begin capture");
        launch();
        ok(cudaStreamEndCapture(s, &graph), "end capture");
        ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    }
    b.reset(ticket0);
    Seen seen;
    uint32_t ticket = ticket0;
    std::vector<float> back;
    for (int lap = 0; lap < laps && !seen.timeout; ++lap) {
        if (!exec) std::shuffle(order.begin(), order.end(), rng);
        std::vector<const Window*> expect;
        for (const Window* v : order)
            if (v->off_rows) expect.push_back(v);
        std::thread host([&] { serve(b, expect, ticket, seen); });
        if (exec) ok(cudaGraphLaunch(exec, s), "graph launch");
        else launch();
        host.join();
        seen.timeout = !drained(b, s) || seen.timeout;
        for (size_t i = 0; i < expect.size(); ++i) ticket = next_ticket(ticket);
        for (const Window* v : order) {
            back.resize(v->out.size());
            ok(cudaMemcpy(back.data(), v->d_out, back.size() * sizeof(float), cudaMemcpyDeviceToHost), "read-back");
            seen.bad_rows += differ(back.data(), v->out.data(), back.size());
        }
        // nothing rang after the last ticket
        seen.bad_word += b.bell->ring != 0 || b.ticket() != ticket;
    }
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (!seen.good()) ++fails;
    std::printf("width %d, k %d%s, %s%s: %zu tickets, %zu pairs off the card; wrong: %zu tickets, %zu choices, %zu inputs, "
                "%zu merged values%s: %s\n",
                b.g.width, b.g.k, b.g.weighted ? ", weighted" : "", how == Launch::Plain ? "plain" : how == Launch::Pdl ? "pdl" : "graph",
                ticket0 ? ", wrapping" : "", seen.tickets, seen.pairs, seen.bad_word, seen.bad_ids, seen.bad_inputs, seen.bad_rows,
                seen.timeout ? ", TIMEOUT" : "", seen.good() ? "bitwise" : "FAIL");
}

// Windows without a pair off the card leave every mapped word alone, and their merge does not wait.
void run_empty(const Bell& b, const std::vector<Window>& windows, cudaStream_t s) {
    b.reset(5);
    int n = 0;
    bool same = true, stalled = false;
    std::vector<float> back;
    for (const Window& v : windows) {
        if (v.off_rows || stalled) continue;
        ok(cudaMemcpy(v.d_out, v.d_card, v.card.size() * sizeof(float), cudaMemcpyDeviceToDevice), "card's rows");
        b.ring(v, s);
        b.merge(v, s);
        stalled = !drained(b, s);
        back.resize(v.card.size());
        ok(cudaMemcpy(back.data(), v.d_out, back.size() * sizeof(float), cudaMemcpyDeviceToHost), "read-back");
        same = same && !differ(back.data(), v.card.data(), back.size());
        ++n;
    }
    const bool good = n && same && !stalled && b.untouched() && b.ticket() == 5;
    if (!good) ++fails;
    std::printf("width %d, k %d: %d windows with nothing off the card, no host: %s\n", b.g.width, b.g.k, n, good ? "untouched" : "FAIL");
}

// An aborted bell: the ring hands nothing over and the merge returns without the host's rows.
void run_abort(const Bell& b, const std::vector<Window>& windows, cudaStream_t s) {
    const Window& v = windows.back();   // Off::All
    b.reset(0);
    b.abort();
    ok(cudaMemcpy(v.d_out, v.d_card, v.card.size() * sizeof(float), cudaMemcpyDeviceToDevice), "card's rows");
    b.ring(v, s);
    b.merge(v, s);
    const bool returned = drained(b, s);
    std::vector<float> back(v.card.size());
    ok(cudaMemcpy(back.data(), v.d_out, back.size() * sizeof(float), cudaMemcpyDeviceToHost), "read-back");
    const bool good = returned && b.untouched() && !differ(back.data(), v.card.data(), back.size());
    if (!good) ++fails;
    std::printf("width %d, k %d: aborted: %s\n", b.g.width, b.g.k, good ? "nothing handed over" : "FAIL");
}

// us per call of `calls` launches in a row, the median of 7 timings on the card
template <class F> double timed(int calls, cudaStream_t s, F&& launch) {
    cudaEvent_t a, z;
    ok(cudaEventCreate(&a), "event");
    ok(cudaEventCreate(&z), "event");
    std::vector<double> us;
    for (int rep = 0; rep < 8; ++rep) {
        ok(cudaEventRecord(a, s), "event");
        for (int i = 0; i < calls; ++i) launch();
        ok(cudaEventRecord(z, s), "event");
        ok(cudaStreamSynchronize(s), "bench");
        float ms = 0;
        ok(cudaEventElapsedTime(&ms, a, z), "event");
        if (rep) us.push_back(ms * 1000. / calls);   // the first warms up
    }
    cudaEventDestroy(a);
    cudaEventDestroy(z);
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

void bench(const Geometry& g, cudaStream_t s) {
    constexpr int kCalls = 400;
    const Bell b(g, {});
    std::printf("\nmicrobench, width %d, k %d: us per call (GB/s of the mapped rows and choices moved)\n", g.width, g.k);
    std::printf("| rows | pairs off | ring, nothing off | ring | merge | ring + host's answer + merge |\n");
    std::printf("| ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (const Off kind : {Off::All, Off::Pairs})
        for (int rows : {1, 2, 4, 8, 16}) {
            const Window none = make_window(g, Off::OnCard, rows, 3, {}), v = make_window(g, kind, rows, 3, {});
            int off = 0, sent = 0;
            for (int p = 0; p < rows * g.k; ++p) off += v.off(p);
            for (int r = 0; r < rows; ++r) sent += v.off_rows >> r & 1;
            const double in = sent * g.width * 4. + rows * g.k * 4., out = off * g.width * 4.;
            b.reset(0);
            const double t_none = timed(kCalls, s, [&] { b.ring(none, s); });
            const double t_ring = timed(kCalls, s, [&] { b.ring(v, s); });   // nothing waits for the host here
            b.bell->done = b.ticket();                                       // the merges find their ticket done
            const double t_merge = timed(kCalls, s, [&] { b.merge(v, s); });
            b.reset(0);
            std::atomic<bool> stop{false};
            std::thread host([&] {   // answers at once: the hand-off alone, without the experts' work
                std::atomic_ref<uint32_t> ring(b.bell->ring), number(b.bell->ticket), done(b.bell->done);
                while (!stop.load(std::memory_order_relaxed)) {
                    if (!ring.load(std::memory_order_acquire)) continue;
                    const uint32_t t = number.load(std::memory_order_relaxed);
                    ring.store(0, std::memory_order_relaxed);
                    done.store(t, std::memory_order_release);
                }
            });
            const double t_trip = timed(kCalls, s, [&] { b.ring(v, s); b.merge(v, s); });
            stop = true;
            host.join();
            std::printf("| %d | %d | %.2f | %.2f (%.1f) | %.2f (%.1f) | %.2f |\n", rows, off, t_none, t_ring, in / t_ring / 1e3, t_merge,
                        out / t_merge / 1e3, t_trip);
            none.free();
            v.free();
        }
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStream_t s = nullptr;
    ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    // the served widths, and one that is no multiple of the kernels' threads
    for (const Geometry& g : {Geometry{3072, 8, false}, Geometry{2048, 8, false}, Geometry{2816, 8, true}, Geometry{1000, 5, true}}) {
        std::normal_distribution<float> nd(1.f, 0.2f);
        std::vector<float> w((size_t) g.width);
        for (float& f : w) f = nd(rng);
        const Bell b(g, w);
        std::vector<Window> windows;
        for (const Off kind : kKinds)
            for (int rows : {1, 2, 3, 7, 16})   // the first and the last layer among them
                windows.push_back(make_window(g, kind, rows, rows == 1 ? 0 : rows == 16 ? 0xff : (int) (rng() % 256), w));
        run_empty(b, windows, s);
        for (const Launch how : {Launch::Plain, Launch::Pdl, Launch::Graph})
            if (!fails) run(b, windows, how, 16, 0, s);
        if (!fails) run(b, windows, Launch::Pdl, 2, 0xffffffffu - 20, s);
        if (!fails) run_abort(b, windows, s);
        for (const Window& v : windows) v.free();
        if (fails) break;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench" && !fails)
        for (const Geometry& g : {Geometry{3072, 8, false}, Geometry{2048, 8, false}}) bench(g, s);
    cudaStreamDestroy(s);
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
