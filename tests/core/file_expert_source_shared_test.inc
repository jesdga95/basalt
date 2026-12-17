struct ScopedShareEnv {
    std::string prev;
    bool had_prev = false;

    explicit ScopedShareEnv(const std::string& val) {
        if (const char* p = std::getenv("BASALT_RAM_TABLE_SHARE")) {
            had_prev = true;
            prev = p;
        }
        basalt::platform::set_env("BASALT_RAM_TABLE_SHARE", val);
    }
    ~ScopedShareEnv() {
        basalt::platform::set_env("BASALT_RAM_TABLE_SHARE", had_prev ? prev : "");
    }
};

void test_shared_complement_pool() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 3;
    constexpr int64_t embedding = 2048;
    constexpr int64_t feed_forward = 512;
    TempDirectory dir;

    const int t24 = kStqPairTypeBase;
    NativeFmt f24;
    std::string err;
    require(native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for shared complement test: " + err);

    const uint64_t total = (uint64_t) f24.bytes * (uint64_t) experts;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t24 << ' ' << t24 << " 0 " << f24.bytes << ' ' << t24 << '\n';
    for (int64_t e = 0; e < experts; ++e)
        os << "e 0 " << e << ' ' << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    require(expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward),
            "could not load synthetic v8 layout for shared complement test: " + err);

    create_experts(dir.path, total, {{0, 'A'}, {f24.bytes, 'B'}, {2 * f24.bytes, 'C'}});

    const std::string group = "fes_shared_test_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    ScopedShareEnv env_guard(group);

    FileExpertSource owner, attacher;
    require(owner.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "owner FileExpertSource::open failed: " + err);
    require(attacher.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "attacher FileExpertSource::open failed: " + err);

    ExpertCache cache;
    require(cache.open(1, layers, experts, (int64_t) f24.bytes, err), "ExpertCache::open failed: " + err);
    const int32_t sl = cache.admit(0, 0);
    require(sl == 0 && cache.fill_slot(sl, owner.blob(0, 0), nullptr, err, (int64_t) f24.bytes),
            "ExpertCache::fill_slot failed: " + err);

    // Owner creates shared complement; spares must be cleared to keep shared memory immutable.
    owner.set_spares(1);
    require(owner.pin_cache_complement(cache, err, /*pin=*/false, {}, -1, 0),
            "owner pin_cache_complement failed: " + err);
    require(owner.complement_shared() && !owner.complement_shared_attached(),
            "expected owner to create shared complement");
    require(owner.spares_free() == 0, "shared complement must have zero mutable spare places");
    require(owner.blob(0, 1)[0] == 'B' && owner.blob(0, 2)[0] == 'C',
            "owner shared complement bytes mismatch");
    require(!owner.spare_release(0, 1), "spare_release must refuse shared read-only complement slot");

    // Attacher attaches to the same shared complement without re-reading the file.
    attacher.set_spares(1);
    require(attacher.pin_cache_complement(cache, err, /*pin=*/false, {}, -1, 0),
            "attacher pin_cache_complement failed: " + err);
    require(attacher.complement_shared() && attacher.complement_shared_attached(),
            "expected attacher to attach to shared complement");
    require(attacher.spares_free() == 0, "attacher shared complement must have zero mutable spare places");
    require(attacher.blob(0, 1)[0] == 'B' && attacher.blob(0, 2)[0] == 'C',
            "attacher shared complement bytes mismatch");
    require(!attacher.spare_release(0, 2), "attacher spare_release must refuse shared read-only complement slot");

    attacher.close();
    owner.close();
    cache.close();
}

// Heterogeneous tiers: the owner's GPU cache holds experts {0, 1} and the attacher's only {0}, so
// their packed complement plans differ ({2} vs {1, 2}) and would fingerprint different regions. The
// canonical shared layout backs every expert at its layout offset, so the attacher still attaches --
// including expert 1, which is core-only for the owner and backed only by the attacher.
void test_shared_complement_heterogeneous() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 3;
    constexpr int64_t embedding = 2048;
    constexpr int64_t feed_forward = 512;
    TempDirectory dir;

    const int t24 = kStqPairTypeBase;
    NativeFmt f24;
    std::string err;
    require(native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for heterogeneous complement test: " + err);

    const uint64_t total = (uint64_t) f24.bytes * (uint64_t) experts;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t24 << ' ' << t24 << " 0 " << f24.bytes << ' ' << t24 << '\n';
    for (int64_t e = 0; e < experts; ++e)
        os << "e 0 " << e << ' ' << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    require(expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward),
            "could not load synthetic v8 layout for heterogeneous complement test: " + err);

    create_experts(dir.path, total, {{0, 'A'}, {f24.bytes, 'B'}, {2 * f24.bytes, 'C'}});

    const std::string group = "fes_shared_het_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    ScopedShareEnv env_guard(group);

    FileExpertSource owner, attacher;
    require(owner.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "owner FileExpertSource::open failed: " + err);
    require(attacher.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "attacher FileExpertSource::open failed: " + err);

    ExpertCache owner_cache, attacher_cache;
    require(owner_cache.open(2, layers, experts, (int64_t) f24.bytes, err), "owner cache open failed: " + err);
    const int32_t os0 = owner_cache.admit(0, 0), os1 = owner_cache.admit(0, 1);
    require(os0 == 0 && os1 == 1 &&
            owner_cache.fill_slot(os0, owner.blob(0, 0), nullptr, err, (int64_t) f24.bytes) &&
            owner_cache.fill_slot(os1, owner.blob(0, 1), nullptr, err, (int64_t) f24.bytes),
            "owner cache fill failed: " + err);
    require(attacher_cache.open(1, layers, experts, (int64_t) f24.bytes, err), "attacher cache open failed: " + err);
    const int32_t as0 = attacher_cache.admit(0, 0);
    require(as0 == 0 && attacher_cache.fill_slot(as0, attacher.blob(0, 0), nullptr, err, (int64_t) f24.bytes),
            "attacher cache fill failed: " + err);

    owner.set_spares(1);
    require(owner.pin_cache_complement(owner_cache, err, /*pin=*/false, {}, -1, 0),
            "owner pin_cache_complement failed: " + err);
    require(owner.complement_shared() && !owner.complement_shared_attached(),
            "expected owner to create the canonical shared complement");

    attacher.set_spares(1);
    require(attacher.pin_cache_complement(attacher_cache, err, /*pin=*/false, {}, -1, 0),
            "attacher pin_cache_complement failed: " + err);
    require(attacher.complement_shared() && attacher.complement_shared_attached(),
            "expected heterogeneous attacher to attach to the canonical shared complement");
    require(attacher.spares_free() == 0, "shared complement must have zero mutable spare places");
    require(attacher.blob(0, 1)[0] == 'B' && attacher.blob(0, 2)[0] == 'C',
            "attacher canonical complement bytes mismatch (expert 1 is owner-core, attacher-backed)");
    // The canonical layout backs every expert in both replicas' offset tables, the owner's core
    // expert 1 included: its bytes are in the shared region, and the adaptive tier must find them
    // (see test_shared_canonical_adaptive_backing).
    require(owner.resident_blob(0, 1) != nullptr && owner.resident_blob(0, 1)[0] == 'B',
            "owner core expert 1 must resolve through the canonical shared complement");
    const uint8_t* attacher_b = attacher.resident_blob(0, 1);
    require(attacher_b != nullptr && attacher_b[0] == 'B',
            "attacher resident bytes for expert 1 must come from its complement view");

    attacher.close();
    owner.close();
    attacher_cache.close();
    owner_cache.close();
}

// Canonical adaptive backing: with the shared canonical layout every expert resolves through
// has_resident() in every replica -- including experts a replica holds GPU-only (core), which the
// packed plan leaves at kNoComplement. has_resident is the predicate the adaptive tier consults on
// both sides of a swap (tiers.cpp resident_spare_swaps / helpers.hpp resident_stage_swaps keep a
// swap whose victim is already backed, skipping only the eviction copy; peer_experts.cpp takes the
// backed-victim path likewise), so this is the contract demote/re-promote with zero spare places
// stands on. Before the canonical offset population, owner.has_resident(0, 1) and
// attacher.has_resident(0, 0) were false here and a swap demoting a core expert stalled.
void test_shared_canonical_adaptive_backing() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 3;
    constexpr int64_t embedding = 2048;
    constexpr int64_t feed_forward = 512;
    TempDirectory dir;

    const int t24 = kStqPairTypeBase;
    NativeFmt f24;
    std::string err;
    require(native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for canonical adaptive backing test: " + err);

    const uint64_t total = (uint64_t) f24.bytes * (uint64_t) experts;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t24 << ' ' << t24 << " 0 " << f24.bytes << ' ' << t24 << '\n';
    for (int64_t e = 0; e < experts; ++e)
        os << "e 0 " << e << ' ' << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    require(expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward),
            "could not load synthetic v8 layout for canonical adaptive backing test: " + err);

    create_experts(dir.path, total, {{0, 'A'}, {f24.bytes, 'B'}, {2 * f24.bytes, 'C'}});

    const std::string group = "fes_shared_adapt_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    ScopedShareEnv env_guard(group);

    FileExpertSource owner, attacher;
    require(owner.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "owner FileExpertSource::open failed: " + err);
    require(attacher.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "attacher FileExpertSource::open failed: " + err);

    ExpertCache owner_cache, attacher_cache;
    require(owner_cache.open(2, layers, experts, (int64_t) f24.bytes, err), "owner cache open failed: " + err);
    const int32_t os0 = owner_cache.admit(0, 0), os1 = owner_cache.admit(0, 1);
    require(os0 == 0 && os1 == 1 &&
            owner_cache.fill_slot(os0, owner.blob(0, 0), nullptr, err, (int64_t) f24.bytes) &&
            owner_cache.fill_slot(os1, owner.blob(0, 1), nullptr, err, (int64_t) f24.bytes),
            "owner cache fill failed: " + err);
    require(attacher_cache.open(1, layers, experts, (int64_t) f24.bytes, err), "attacher cache open failed: " + err);
    const int32_t as0 = attacher_cache.admit(0, 0);
    require(as0 == 0 && attacher_cache.fill_slot(as0, attacher.blob(0, 0), nullptr, err, (int64_t) f24.bytes),
            "attacher cache fill failed: " + err);

    owner.set_spares(1);
    require(owner.pin_cache_complement(owner_cache, err, /*pin=*/false, {}, -1, 0),
            "owner pin_cache_complement failed: " + err);
    attacher.set_spares(1);
    require(attacher.pin_cache_complement(attacher_cache, err, /*pin=*/false, {}, -1, 0),
            "attacher pin_cache_complement failed: " + err);
    require(owner.arena_kind() == ArenaKind::SharedCanonical &&
                attacher.arena_kind() == ArenaKind::SharedCanonical,
            "canonical replicas must report SharedCanonical");
    require(owner.complement_shared() && attacher.complement_shared_attached(),
            "expected canonical owner + attacher");

    // Zero spare places in both replicas: a demote must not need one, because every victim's
    // bytes are already in the shared region.
    require(owner.spares_free() == 0 && attacher.spares_free() == 0,
            "canonical shared complement must carry zero mutable spare places");
    uint64_t off = 0;
    require(owner.spare_take(0, off, 1) == nullptr && attacher.spare_take(0, off, 0) == nullptr,
            "spare_take must refuse: the canonical complement has no free places to hand out");

    // Every expert is resident-backed in both replicas, core experts included.
    for (int64_t e = 0; e < experts; ++e) {
        require(owner.has_resident(0, e), "owner must back expert " + std::to_string(e) + " in the canonical layout");
        require(attacher.has_resident(0, e),
                "attacher must back expert " + std::to_string(e) + " in the canonical layout");
    }
    const char want[3] = {'A', 'B', 'C'};
    for (int64_t e = 0; e < experts; ++e) {
        require(owner.resident_blob(0, e) != nullptr && owner.resident_blob(0, e)[0] == want[e],
                "owner resident bytes mismatch for expert " + std::to_string(e));
        require(attacher.resident_blob(0, e) != nullptr && attacher.resident_blob(0, e)[0] == want[e],
                "attacher resident bytes mismatch for expert " + std::to_string(e));
    }

    // A -> B -> A at the predicate level the swapper consults: demoting core expert 1 (owner) or
    // core expert 0 (attacher) finds a backed victim, and re-promoting it finds a backed incoming,
    // with no spare place taken and the shared bytes unchanged throughout.
    for (int cycle = 0; cycle < 2; ++cycle) {
        require(owner.has_resident(0, 2) && owner.has_resident(0, 1),
                "owner demote/re-promote predicates must hold (cycle " + std::to_string(cycle) + ")");
        require(attacher.has_resident(0, 1) && attacher.has_resident(0, 0),
                "attacher demote/re-promote predicates must hold (cycle " + std::to_string(cycle) + ")");
        require(owner.resident_blob(0, 1)[0] == 'B' && attacher.resident_blob(0, 0)[0] == 'A',
                "shared bytes must survive the cycle unchanged");
    }

    attacher.close();
    owner.close();
    attacher_cache.close();
    owner_cache.close();
}

// Packed-sharing gate (the upstream narrowing): with an explicit resident budget the shared packed
// region is immutable, so a replica that requested mutable spare places keeps its private packed
// backing instead of sharing; with no spares requested it shares as the owner. The canonical layout
// (no explicit budget) is the distinct exempt case, covered by
// test_shared_canonical_adaptive_backing.
void test_shared_packed_gate() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 3;
    constexpr int64_t embedding = 2048;
    constexpr int64_t feed_forward = 512;
    TempDirectory dir;

    const int t24 = kStqPairTypeBase;
    NativeFmt f24;
    std::string err;
    require(native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for packed gate test: " + err);

    const uint64_t total = (uint64_t) f24.bytes * (uint64_t) experts;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t24 << ' ' << t24 << " 0 " << f24.bytes << ' ' << t24 << '\n';
    for (int64_t e = 0; e < experts; ++e)
        os << "e 0 " << e << ' ' << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    require(expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward),
            "could not load synthetic v8 layout for packed gate test: " + err);

    create_experts(dir.path, total, {{0, 'A'}, {f24.bytes, 'B'}, {2 * f24.bytes, 'C'}});
    const std::vector<std::pair<int32_t, int32_t>> rank{{0, 1}, {0, 2}};
    const uint64_t stamp = std::chrono::steady_clock::now().time_since_epoch().count();

    {   // spares requested: packed sharing refused, private packed backing with places kept
        ScopedShareEnv env_guard("fes_packed_gate_adj_" + std::to_string(stamp));
        FileExpertSource src;
        require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
                "gate-adaptive FileExpertSource::open failed: " + err);
        ExpertCache cache;
        require(cache.open(1, layers, experts, (int64_t) f24.bytes, err), "gate-adaptive cache open failed: " + err);
        const int32_t sl = cache.admit(0, 0);
        require(sl == 0 && cache.fill_slot(sl, src.blob(0, 0), nullptr, err, (int64_t) f24.bytes),
                "gate-adaptive cache fill failed: " + err);
        src.set_spares(1);
        require(src.pin_cache_complement(cache, err, /*pin=*/false, {}, -1, /*headroom_bytes=*/0,
                                         /*budget_bytes=*/1ull << 30, &rank),
                "gate-adaptive pin_cache_complement failed: " + err);
        require(!src.complement_shared(),
                "packed sharing must be refused when spare places were requested");
        require(src.arena_kind() == ArenaKind::PrivatePacked,
                "gated-off packed replica must report PrivatePacked");
        require(src.spares_free() >= 1, "private packed backing must keep its spare places");
        require(!src.has_resident(0, 0) && src.has_resident(0, 1) && src.has_resident(0, 2),
                "private packed backing must hold exactly the packed complement {1, 2}");
        require(src.resident_blob(0, 1) != nullptr && src.resident_blob(0, 1)[0] == 'B' &&
                    src.resident_blob(0, 2) != nullptr && src.resident_blob(0, 2)[0] == 'C',
                "private packed resident bytes mismatch");
        src.close();
        cache.close();
    }

    {   // no spares requested: packed sharing proceeds as owner
        ScopedShareEnv env_guard("fes_packed_gate_static_" + std::to_string(stamp));
        FileExpertSource src;
        require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
                "gate-static FileExpertSource::open failed: " + err);
        ExpertCache cache;
        require(cache.open(1, layers, experts, (int64_t) f24.bytes, err), "gate-static cache open failed: " + err);
        const int32_t sl = cache.admit(0, 0);
        require(sl == 0 && cache.fill_slot(sl, src.blob(0, 0), nullptr, err, (int64_t) f24.bytes),
                "gate-static cache fill failed: " + err);
        require(src.pin_cache_complement(cache, err, /*pin=*/false, {}, -1, /*headroom_bytes=*/0,
                                         /*budget_bytes=*/1ull << 30, &rank),
                "gate-static pin_cache_complement failed: " + err);
        require(src.complement_shared() && !src.complement_shared_attached(),
                "packed sharing must proceed when no spare places were requested");
        require(src.arena_kind() == ArenaKind::SharedPacked,
                "static packed owner must report SharedPacked");
        require(src.spares_free() == 0, "shared packed complement must carry no spare places");
        require(!src.has_resident(0, 0) && src.has_resident(0, 1) && src.has_resident(0, 2),
                "shared packed backing must hold exactly the packed complement {1, 2}");
        require(src.resident_blob(0, 1) != nullptr && src.resident_blob(0, 1)[0] == 'B' &&
                    src.resident_blob(0, 2) != nullptr && src.resident_blob(0, 2)[0] == 'C',
                "shared packed resident bytes mismatch");
        src.close();
        cache.close();
    }
}
