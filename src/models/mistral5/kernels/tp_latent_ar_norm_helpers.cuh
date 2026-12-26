// src/models/mistral5/kernels/tp_latent_ar_norm_helpers.cuh - helpers for tp_latent_ar_norm_kernel in tp_ops.cu: the
// host-doorbell spin for a row, and the BASALT_TP_TIMING segment timing (§7.2-lite for TP: block-0 clock64 segment
// sums in cycles, buckets by
// rows<=4 / 5..31 / >=32; segments: 0 entry->bell done, 1 merge read, 2 exchange wait, 3 pairsum+norm).
//
// Part of tp_ops.cu: it is included there in the tp_latent_combine_allreduce_norm section, inside the same
// anonymous namespace (SyncArgs comes from tp_exchange.cuh).
static void tpseg_ensure() {
    if (g_tpseg_mapped) return;
    if (cudaHostAlloc((void**) &g_tpseg_mapped, 3 * 4 * sizeof(unsigned long long), cudaHostAllocMapped) != cudaSuccess) return;
    if (cudaHostAlloc((void**) &g_tpseg_n_mapped, 3 * sizeof(unsigned long long), cudaHostAllocMapped) != cudaSuccess) return;
    memset(g_tpseg_mapped, 0, 3 * 4 * sizeof(unsigned long long));
    memset(g_tpseg_n_mapped, 0, 3 * sizeof(unsigned long long));
}
struct TpSegPrinter {
    TpSegPrinter() { if (std::getenv("BASALT_TP_TIMING")) tpseg_ensure(); }
    ~TpSegPrinter() { print(); }
    static void print() {
        if (!g_tpseg_mapped) return;
        int khz = 0, cur = 0;
        cudaGetDevice(&cur);
        cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, cur);
        const double ghz = khz / 1e6;
        for (int b = 0; b < 3; ++b) {
            const uint64_t n = g_tpseg_n_mapped[b];
            if (!n) continue;
            double us[4];
            uint64_t cyc[4];
            for (int i = 0; i < 4; ++i) {
                cyc[i] = g_tpseg_mapped[b * 4 + i] / n;
                us[i] = g_tpseg_mapped[b * 4 + i] / (double) n / (ghz * 1e3);
            }
            basalt::log::info("basalt mistral5",
                              "TPSEG bucket%d: %llu launches, bell %.2f us, merge %.2f, exchange %.2f, sum+norm %.2f (cycles/launch bell=%llu merge=%llu exch=%llu sum=%llu)",
                    b, (unsigned long long) n, us[0], us[1], us[2], us[3],
                    (unsigned long long) cyc[0], (unsigned long long) cyc[1],
                    (unsigned long long) cyc[2], (unsigned long long) cyc[3]);
        }
    }
    static bool g_tp_timing_on_host;
};
bool TpSegPrinter::g_tp_timing_on_host = false;
static TpSegPrinter g_tpseg_printer;

__device__ __forceinline__ bool doorbell_spin_tp(const uint32_t* flag, uint32_t want, const uint32_t* bell_abort,
                                                 const uint32_t* tp_abort, uint32_t* timeout_flag, int abort_every) {
    int until_abort = abort_every;
    for (;;) {
        if (--until_abort == 0) {
            if (bell_abort && bk::doorbell_load_relaxed(bell_abort)) {
                if (tp_abort && timeout_flag) give_up(tp_abort, timeout_flag);
                return false;
            }
            if (tp_abort && bk::doorbell_load_relaxed(tp_abort)) return false;
            until_abort = abort_every;
        }
        if (bk::doorbell_load_relaxed(flag) == want) {
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
            return true;
        }
        spin_pause();
    }
}

inline void tpseg_note_launch() {
    static const bool tp_timing_env = std::getenv("BASALT_TP_TIMING") != nullptr;
    if (tp_timing_env) {
        static bool tp_timing_set = false;
        if (!tp_timing_set) {
            TpSegPrinter::g_tp_timing_on_host = true;
            tp_timing_set = true;
        }
        static unsigned long long tp_launches = 0;
        if ((++tp_launches % 5000) == 0) TpSegPrinter::print();
    }
}

__device__ __forceinline__ void tpseg_accumulate(unsigned long long* tpseg, unsigned long long* tpseg_n, uint64_t t0, uint64_t t1,
                                                 uint64_t t2, uint64_t t3) {
    const uint64_t t4 = clock64();
    const int b = gridDim.x <= 4 ? 0 : gridDim.x < 32 ? 1 : 2;
    atomicAdd(&tpseg[b * 4 + 0], t1 - t0);
    atomicAdd(&tpseg[b * 4 + 1], t2 - t1);
    atomicAdd(&tpseg[b * 4 + 2], t3 - t2);
    atomicAdd(&tpseg[b * 4 + 3], t4 - t3);
    atomicAdd(&tpseg_n[b], 1ULL);
}
