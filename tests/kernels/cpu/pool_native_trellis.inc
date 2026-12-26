// tests/kernels/cpu/pool_native_trellis.inc - the trellis formats (EXL3 and STQ PAIR1) on the pool, for
// pool_native_test.cpp, which includes this inside its unnamed namespace.
//
// The check's blobs, inputs and outputs each lie against a guard page, so a pool task that leaves its rows stops the test.

constexpr float kTrellisUnset = -1.2345e30f;

using GuardRows = std::vector<std::unique_ptr<guard_pages::Buffer>>;

constexpr int pair1_w18(int n) { return cpu::kStqPairW18TypeBase + (n - cpu::kStqPairW18MinN) / 2; }

// {gate/up, down}: the W16 PAIR1 rate n for both, the W18 one, an EXL3 type
std::pair<int, int> w16(int n) { return {cpu::stq_pair_type_from_n(n), cpu::stq_pair_type_from_n(n)}; }
std::pair<int, int> w18(int n) { return {pair1_w18(n), pair1_w18(n)}; }
std::pair<int, int> exl3(int k2) { return {cpu::kExl3TypeBase + k2, cpu::kExl3TypeBase + k2}; }

struct TrellisExpert {
    cpu::NativeFmt f{};
    std::unique_ptr<guard_pages::Buffer> blob{};
    std::vector<std::vector<float>> want{};   // per token slot, one thread's output for it
};

// Random codewords and signed fp16 vectors of the sizes real files have.  Even seeds end the blob at a guard page, odd
// ones start it after one.
bool make_trellis(std::pair<int, int> types, int n_in, int n_ff, uint64_t seed, TrellisExpert& e) {
    std::string err;
    if (!cpu::native_fmt(types.first, types.second, n_in, n_ff, e.f, err, 10.f)) {
        std::printf("native_fmt(%d, %d, %d x %d): %s\n", types.first, types.second, n_in, n_ff, err.c_str());
        return false;
    }
    std::mt19937_64 rng(seed);
    e.blob = std::make_unique<guard_pages::Buffer>(e.f.bytes, seed % 2 == 0);
    const size_t trellis = e.f.bytes - e.f.tail;
    for (size_t i = 0; i < trellis; i += 8) {
        const uint64_t v = rng();
        std::memcpy(e.blob->data() + i, &v, std::min<size_t>(8, trellis - i));
    }
    std::uniform_real_distribution<float> suh(0.004f, 0.02f), svh(0.6f, 1.6f);
    const int widths[6] = {n_in, n_ff, n_in, n_ff, n_ff, n_in};
    uint8_t* p = e.blob->data() + trellis;
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < widths[m]; ++i, p += 2) {
            const float mag = m % 2 ? svh(rng) : suh(rng);
            const uint16_t h = basalt::kernels::f16_from_f32((rng() & 1) ? -mag : mag);
            std::memcpy(p, &h, 2);
        }
    return true;
}

GuardRows trellis_inputs(int n_in, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    GuardRows x;
    for (int t = 0; t < MAXT; ++t) {
        x.push_back(std::make_unique<guard_pages::Buffer>((size_t) n_in * sizeof(float), t % 2 == 0));
        for (int i = 0; i < n_in; ++i) x.back()->floats()[i] = nd(rng);
    }
    return x;
}

// The expert's outputs for every token slot on this thread, each token alone.
void trellis_serial(TrellisExpert& e, const GuardRows& x) {
    const cpu::Exl3Isa isa = cpu::exl3_isa();
    const int n_in = (int) e.f.n_embd, n_ff = (int) e.f.n_ff;
    const uint8_t* blob = e.blob->data();
    std::vector<float> h((size_t) n_ff);
    e.want.assign(x.size(), std::vector<float>((size_t) n_in));
    for (size_t t = 0; t < x.size(); ++t) {
        const float* xp[1] = {x[t]->floats()};
        const float* hp[1] = {h.data()};
        float* fp[1] = {h.data()};
        float* op[1] = {e.want[t].data()};
        if (cpu::stq_pair_supported(e.f.gu_type)) {
            cpu::stq_gu_rows(isa, e.f, blob, xp, 1, fp, 0, n_ff);
            cpu::stq_down_rows(isa, e.f, blob, hp, 1, op, 0, n_in);
        } else {
            cpu::exl3_gu_rows(isa, e.f, blob, xp, 1, fp, 0, n_ff);
            cpu::exl3_down_rows(isa, e.f, blob, hp, 1, op, 0, n_in);
        }
    }
}

// The experts of one kind of layer, the first one's format the layer's, and their inputs, one per token slot.
struct TrellisSet {
    const char* name;
    int n_in, n_ff;
    std::vector<std::pair<int, int>> types;
    std::vector<TrellisExpert> ex{};
    GuardRows x{};
};

// One layer of a set (which must stay where it is): the pool's jobs and the rows they write, got[expert * MAXT + token].
struct TrellisLayer {
    const TrellisSet* set;
    std::vector<cpu::ExpertJobMulti> jobs{};
    GuardRows got{};
};

TrellisLayer trellis_layer(const TrellisSet& s, int n, std::mt19937& rng) {
    TrellisLayer l{&s};
    l.jobs.resize((size_t) n);
    for (int e = 0; e < n; ++e) {
        const TrellisExpert& te = s.ex[(size_t) e % s.ex.size()];
        cpu::ExpertJobMulti& j = l.jobs[(size_t) e];
        j.blob = te.blob->data();
        j.fmt = &te.f;
        j.nt = 1 + (int) (rng() % MAXT);
        for (int t = 0; t < MAXT; ++t) {
            l.got.push_back(std::make_unique<guard_pages::Buffer>((size_t) s.n_in * sizeof(float), (e + t) % 2 == 0));
            if (t >= j.nt) continue;
            j.nact[t] = s.x[(size_t) t]->floats();
            j.out[t] = l.got.back()->floats();
        }
    }
    return l;
}

// The layer on the pool with its workers as they are: every row one thread's bits, and nothing in the rows of a token
// slot its expert does not have.
bool trellis_run(cpu::ExpertPool& pool, TrellisLayer& l, bool halves) {
    const TrellisSet& s = *l.set;
    const int n = (int) l.jobs.size();
    const size_t width = (size_t) s.n_in;
    for (const auto& row : l.got) std::fill_n(row->floats(), width, kTrellisUnset);
    if (!halves) pool.run_split_multi_native(s.ex[0].f, l.jobs.data(), n);
    else if (pool.start_split_multi_native(s.ex[0].f, l.jobs.data(), n)) pool.finish_split_multi_native();
    for (int e = 0; e < n; ++e)
        for (int t = 0; t < MAXT; ++t) {
            const TrellisExpert& te = s.ex[(size_t) e % s.ex.size()];
            const int nt = l.jobs[(size_t) e].nt;
            const float* row = l.got[(size_t) e * MAXT + (size_t) t]->floats();
            const bool ok = t < nt ? std::memcmp(te.want[(size_t) t].data(), row, width * sizeof(float)) == 0
                                   : std::all_of(row, row + width, [](float v) { return v == kTrellisUnset; });
            if (ok) continue;
            std::printf("MISMATCH %s %d x %d: %d experts, %d active workers, %d groups, %s, expert %d (types %d, %d) token "
                        "%d of %d\n", s.name, s.n_in, s.n_ff, n, pool.active_workers(), pool.groups(),
                        halves ? "start/finish" : "run", e, te.f.gu_type, te.f.d_type, t, nt);
            return false;
        }
    return true;
}

// Trellis layers on the pool, bit for bit one thread's: PAIR1 experts of mixed rates and windows, whose rows the pool
// finishes a 128-row block at a time, EXL3 ones, and layers that hold both, whichever comes first; up to more experts
// than the pool has buffers, 1 to 8 tokens each, whole runs and start/finish pairs.  The parts follow the active worker
// count, so small layers run at every count from 1 to 19, down to an expert of one block, which all its parts share.
int trellis_pool_check(int workers) {
    constexpr int kMost = 19;
    int bad = 0, runs = 0;
    const auto check = [&](cpu::ExpertPool& pool, const TrellisSet& s, int n, const std::vector<int>& counts,
                           std::mt19937& rng) {
        TrellisLayer l = trellis_layer(s, n, rng);
        for (const int k : counts) {
            pool.set_active_workers(k);
            for (const bool halves : {false, true}) {
                ++runs;
                bad += !trellis_run(pool, l, halves);
            }
        }
        pool.set_active_workers(pool.workers());
    };

    TrellisSet sets[] = {
        {"PAIR1 W16", 512, 384, {w16(46), w16(40), w16(54), w16(16), w16(64)}},
        {"PAIR1 W18 and W16", 512, 384, {w18(46), {w16(46).first, pair1_w18(48)}, {pair1_w18(64), w16(44).first}, w16(28)}},
        {"EXL3", 512, 384, {exl3(6), exl3(4)}},
        {"PAIR1 and EXL3", 512, 384, {w16(46), exl3(6), w18(44)}},
        {"EXL3 and PAIR1", 384, 640, {exl3(6), w16(46), w16(24)}},
        {"PAIR1", 128, 128, {w16(46), w18(50), w16(34)}},
    };
    // a real expert's width, whose down rows come in far more parts than the small geometries'
    TrellisSet wide = {"PAIR1", 5120, 2304, {w16(46), w18(46)}};
    uint64_t seed = 1;
    const auto make = [&](TrellisSet& s) {
        s.x = trellis_inputs(s.n_in, 0x57a1u + (uint32_t) seed);
        for (const auto& types : s.types) {
            s.ex.emplace_back();
            if (!make_trellis(types, s.n_in, s.n_ff, seed++, s.ex.back())) return false;
            trellis_serial(s.ex.back(), s.x);
        }
        return true;
    };
    for (TrellisSet& s : sets)
        if (!make(s)) return 1;
    if (!make(wide)) return 1;

    std::mt19937 rng(11);
    {
        cpu::ExpertPool pool(workers);
        const std::vector<int> counts = {workers, 1, std::max(1, workers / 2)};
        for (const TrellisSet& s : sets)
            for (const int n : {1, 2, 3, 6, 24, 96, 100}) check(pool, s, n, counts, rng);
        for (const int n : {1, 2, 5}) check(pool, wide, n, counts, rng);
    }
    {
        cpu::ExpertPool pool(kMost);
        std::vector<int> every;
        for (int k = 1; k <= kMost; ++k) every.push_back(k);
        for (const TrellisSet& s : sets)
            for (const int n : {1, 2, 3}) check(pool, s, n, every, rng);
        check(pool, wide, 1, {kMost}, rng);
        // Small layers of every kind back to back, with nothing between them that waits for the workers to park (as
        // set_active_workers does): a worker late out of one batch meets the next one's parts, formats and block counts.
        // Now and then the workers have gone to sleep.
        std::vector<TrellisLayer> layers;
        for (const TrellisSet& s : sets)
            for (const int n : {1, 2, 3}) layers.push_back(trellis_layer(s, n, rng));
        for (int i = 0; i < 1500; ++i) {
            if (i % 128 == 127)
                std::this_thread::sleep_for(cpu::ExpertPool::kSpinBeforeSleep + std::chrono::milliseconds(5));
            ++runs;
            bad += !trellis_run(pool, layers[rng() % layers.size()], (rng() & 1) != 0);
        }
    }
    {
        // split_by_groups: a start/finish pair cuts the rows once per group, at any row, and quantizes an expert's
        // intermediate whole
        const std::vector<int> cores = cpu::detect_cpu_topology(false).worker_cores;
        cpu::ExpertPool pool(std::max(3, std::min(7, workers)));
        if (cores.size() >= 3 && pool.split_by_groups({{cores[0]}, {cores[1]}, {cores[2]}})) {
            for (const TrellisSet& s : sets)
                for (const int n : {1, 2, 5}) check(pool, s, n, {pool.workers(), 1, 3}, rng);
        } else {
            std::printf("pool_native_test: trellis layers by groups SKIPPED (fewer than 3 cores, or no pinning here)\n");
        }
    }
    std::printf("pool_native_test: %d trellis runs, %d mismatches\n", runs, bad);
    return bad;
}

// PAIR1 layers of 5120 x 2304 on the pool, from DRAM: more experts than a cache holds, taken in turns.
void trellis_pool_bench(cpu::ExpertPool& pool) {
    constexpr int kIn = 5120, kMid = 2304, kExperts = 24, kMostExperts = 6, kReps = 60, kWarmUp = 4;
    const GuardRows x = trellis_inputs(kIn, 0x57a3u);
    std::vector<std::vector<float>> out((size_t) kMostExperts * MAXT, std::vector<float>((size_t) kIn));
    for (const std::pair<int, int>& types : {w16(46), w18(46)}) {
        std::vector<TrellisExpert> ex((size_t) kExperts);
        for (int e = 0; e < kExperts; ++e)
            if (!make_trellis(types, kIn, kMid, 100 + (uint64_t) e, ex[(size_t) e])) return;
        const cpu::NativeFmt& f = ex[0].f;
        int next = 0;
        for (const std::pair<int, int>& shape : {std::pair<int, int>{1, 1}, {1, 3}, {2, 1}, {2, 3}, {4, 2}, {6, 1}, {6, 4}}) {
            const int n = shape.first, nt = shape.second;
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
            std::vector<double> us;
            for (int rep = -kWarmUp; rep < kReps; ++rep) {
                for (int e = 0; e < n; ++e) {
                    cpu::ExpertJobMulti& j = jobs[(size_t) e];
                    j.blob = ex[(size_t) (next++ % kExperts)].blob->data();
                    j.nt = nt;
                    for (int t = 0; t < nt; ++t) {
                        j.nact[t] = x[(size_t) t]->floats();
                        j.out[t] = out[(size_t) e * MAXT + (size_t) t].data();
                    }
                }
                const double t0 = now_ms();
                pool.run_split_multi_native(f, jobs.data(), n);
                if (rep >= 0) us.push_back((now_ms() - t0) * 1e3);
            }
            std::sort(us.begin(), us.end());
            const double med = us[us.size() / 2];
            std::printf("  PAIR1 W%d n%d %d x %d: %d experts x %d tokens, %d workers + host: median %.1f us (%.1f GB/s)\n",
                        cpu::stq_pair_window(f.gu_type), cpu::stq_pair_n(f.gu_type), kIn, kMid, n, nt, pool.workers(), med,
                        (double) n * (double) f.bytes / (med * 1e3));
        }
    }
}
