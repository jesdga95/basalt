// src/models/mistral5/kernels/tp_ops_common_test.inc - shared CUDA test harness for tp_ops_test.cpp.
// Included by tp_ops_test.cpp inside its anonymous namespace.

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        const cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));             \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

int g_pass = 0, g_fail = 0;

void expect(bool ok, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", buf);
    (ok ? g_pass : g_fail)++;
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uni(float lo, float hi) { return lo + (hi - lo) * (float) ((next() >> 40) * (1.0 / 16777216.0)); }
    int below(int n) { return (int) (next() % (uint64_t) n); }
};

const float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr int kExperts = 512;
constexpr float kEps = 1e-5f;

template <class T>
struct DBuf {
    int dev = -1;
    T* p = nullptr;
    size_t n = 0;
    DBuf() = default;
    DBuf(int d, size_t count) { alloc(d, count); }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    ~DBuf() {
        if (p) {
            cudaSetDevice(dev);
            cudaFree(p);
        }
    }
    void alloc(int d, size_t count) {
        dev = d;
        n = count;
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&p, count * sizeof(T) + 256));
        CK(cudaMemset(p, 0, count * sizeof(T)));
        // Nonblocking test streams can use the buffer as soon as alloc returns.
        CK(cudaStreamSynchronize(0));
    }
    void up(const std::vector<T>& v) {
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(0));
    }
    std::vector<T> down(size_t count = 0) const {
        std::vector<T> v(count ? count : n);
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

// The two ranks: devices 0 and 1, a stream each, and a sync pair.
struct Ranks {
    int dev[2] = {0, 1};
    cudaStream_t st[2] = {};
    bk::TpSync sync[2];
    bk::TpLink link = bk::TpLink::P2P;
    Ranks(bk::TpLink l, int max_f32) : link(l) {
        std::string err;
        if (!bk::tp_sync_alloc(sync, dev[0], dev[1], max_f32, 0, l, err, false, false, /*words=*/true)) {
            std::fprintf(stderr, "tp_sync_alloc: %s\n", err.c_str());
            std::exit(1);
        }
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(dev[r]));
            CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
        }
    }
    ~Ranks() {
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(dev[r]);
            cudaStreamSynchronize(st[r]);
            cudaStreamDestroy(st[r]);
        }
        bk::tp_sync_free(sync);
    }
    const char* name() const { return link == bk::TpLink::P2P ? "P2P" : "Host"; }
    void sync_all() {
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(dev[r]));
            CK(cudaStreamSynchronize(st[r]));
        }
    }
    bool healthy() const { return !bk::tp_sync_timed_out(sync[0]) && !bk::tp_sync_timed_out(sync[1]); }
    // Both ranks' launches at once, rank 1's on a thread of its own as TpWorker runs it: a rank's host thread may block
    // (a module's first load waits for the card) while its exchange spins on the peer's.
    void pair(const std::function<void(int)>& f) {
        std::thread t([&] {
            CK(cudaSetDevice(dev[1]));
            f(1);
        });
        CK(cudaSetDevice(dev[0]));
        f(0);
        t.join();
        sync_all();
    }
    void run(const std::function<void(int, cudaStream_t)>& f) {
        pair([&](int r) { f(r, st[r]); });
    }
};

// A captured graph per rank of `f`, replayed together.
struct Graphs {
    Ranks& rk;
    cudaGraphExec_t ex[2] = {};
    Graphs(Ranks& r, const std::function<void(int, cudaStream_t)>& f) : rk(r) {
        for (int i = 0; i < 2; ++i) {
            CK(cudaSetDevice(rk.dev[i]));
            cudaGraph_t g = nullptr;
            CK(cudaStreamBeginCapture(rk.st[i], cudaStreamCaptureModeThreadLocal));
            f(i, rk.st[i]);
            CK(cudaStreamEndCapture(rk.st[i], &g));
            CK(cudaGraphInstantiate(&ex[i], g, 0));
            CK(cudaGraphDestroy(g));
        }
    }
    ~Graphs() {
        for (int i = 0; i < 2; ++i) {
            cudaSetDevice(rk.dev[i]);
            cudaGraphExecDestroy(ex[i]);
        }
    }
    void replay() {
        rk.pair([&](int i) {
            CK(cudaGraphLaunch(ex[i], rk.st[i]));
            (void) cudaStreamQuery(rk.st[i]);   // flush to the card, so the peer's wait is not behind our batching
        });
    }
};

bool has_nan(const std::vector<float>& v) {
    for (float x : v)
        if (std::isnan(x)) return true;
    return false;
}

double max_diff(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0;
    for (size_t i = 0; i < b.size(); ++i) m = std::max(m, std::fabs((double) a[i] - b[i]));
    return m;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
