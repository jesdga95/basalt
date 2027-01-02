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

    // Owner creates the shared complement (no adaptive spares requested: static sharing).
    require(owner.pin_cache_complement(cache, err, /*pin=*/false, {}, -1, 0),
            "owner pin_cache_complement failed: " + err);
    require(owner.complement_shared() && !owner.complement_shared_attached(),
            "expected owner to create shared complement");
    require(owner.spares_free() == 0, "shared complement must have zero mutable spare places");
    require(owner.blob(0, 1)[0] == 'B' && owner.blob(0, 2)[0] == 'C',
            "owner shared complement bytes mismatch");
    require(!owner.spare_release(0, 1), "spare_release must refuse shared read-only complement slot");

    // Attacher attaches to the same shared complement without re-reading the file.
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

    require(owner.pin_cache_complement(owner_cache, err, /*pin=*/false, {}, -1, 0),
            "owner pin_cache_complement failed: " + err);
    require(owner.complement_shared() && !owner.complement_shared_attached(),
            "expected owner to create the canonical shared complement");

    require(attacher.pin_cache_complement(attacher_cache, err, /*pin=*/false, {}, -1, 0),
            "attacher pin_cache_complement failed: " + err);
    require(attacher.complement_shared() && attacher.complement_shared_attached(),
            "expected heterogeneous attacher to attach to the canonical shared complement");
    require(attacher.spares_free() == 0, "shared complement must have zero mutable spare places");
    require(attacher.blob(0, 1)[0] == 'B' && attacher.blob(0, 2)[0] == 'C',
            "attacher canonical complement bytes mismatch (expert 1 is owner-core, attacher-backed)");
    // The canonical layout backs every expert in both replicas' offset tables, the owner's core
    // expert 1 included: its bytes resolve through the canonical complement (physical backing;
    // adaptive policy membership is the logical mirror, see test_shared_canonical_adaptive_backing).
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

// Canonical adaptive backing + logical mirror: physical backing resolves every expert through
// has_resident() in every replica (core experts included), while adaptive policy reads
// has_resident_logical(): the replica-local packed membership and spare allocator, evolving
// exactly like a private replica's (spare_land/spare_release with recycling), so swap decisions
// under sharing match private ones. Physical spare places stay zero (the region is immutable);
// logical places are bookkeeping whose payloads resolve through the canonical places.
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

    // Physical backing: every expert resolves in both replicas, core experts included, and the
    // physical complement carries no mutable spare places.
    require(owner.spares_free() == 0 && attacher.spares_free() == 0,
            "canonical shared complement must carry zero mutable spare places");
    for (int64_t e = 0; e < experts; ++e) {
        require(owner.has_resident(0, e), "owner must back expert " + std::to_string(e) + " in the canonical layout");
        require(attacher.has_resident(0, e),
                "attacher must back expert " + std::to_string(e) + " in the canonical layout");
    }

    // Logical mirror: packed subsets per replica (owner cache {0, 1} -> {2}; attacher {0} -> {1, 2}),
    // evolving through spare_take/spare_land/spare_release exactly like the private packed allocator.
    require(owner.logical_mode() && attacher.logical_mode(),
            "adaptive canonical replicas must run the logical mirror");
    require(!owner.has_resident_logical(0, 0) && !owner.has_resident_logical(0, 1) &&
                owner.has_resident_logical(0, 2),
            "owner logical membership must be its packed complement {2}");
    require(!attacher.has_resident_logical(0, 0) && attacher.has_resident_logical(0, 1) &&
                attacher.has_resident_logical(0, 2),
            "attacher logical membership must be its packed complement {1, 2}");
    require(!owner.pinned_logical(0, 2) && !attacher.pinned_logical(0, 2),
            "unpinned test arena: logical pin must report unpinned");
    uint64_t off = 0;
    require(owner.spare_take(0, off, 1) != nullptr, "owner logical spare take must succeed");
    require(owner.spare_land(0, 1, off), "owner logical spare land must succeed");
    require(owner.has_resident_logical(0, 1), "owner logical membership must gain expert 1 on land");
    require(owner.spare_release(0, 2), "owner logical release of packed expert 2 must succeed");
    require(!owner.has_resident_logical(0, 2), "owner logical membership must lose expert 2 on release");
    require(owner.spare_take(0, off, 2) != nullptr, "owner logical take must reuse the recycled place");
    owner.spare_return(0, off);
    require(attacher.spare_take(0, off, 0) != nullptr, "attacher logical spare take must succeed");
    require(attacher.spare_land(0, 0, off), "attacher logical spare land must succeed");
    require(attacher.has_resident_logical(0, 0), "attacher logical membership must gain expert 0 on land");
    require(attacher.spare_release(0, 0), "attacher logical release must succeed");
    require(!attacher.has_resident_logical(0, 0), "attacher logical membership must lose expert 0 on release");
    require(owner.has_resident(0, 1) && attacher.has_resident(0, 0),
            "physical canonical backing must be unaffected by logical transitions");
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

// Logical parity: a canonical replica with adaptive spares requested must track a private packed
// replica transition-for-transition -- spare_take success/failure, spare_land, spare_release and
// recycling of the incoming expert's packed slot -- so swap decisions under sharing match private.
void test_shared_canonical_logical_parity() {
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
            "PAIR1 native_fmt unavailable for logical parity test: " + err);
    const uint64_t total = (uint64_t) f24.bytes * (uint64_t) experts;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t24 << ' ' << t24 << " 0 " << f24.bytes << ' ' << t24 << '\n';
    for (int64_t e = 0; e < experts; ++e)
        os << "e 0 " << e << ' ' << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    require(expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward),
            "could not load synthetic v8 layout for logical parity test: " + err);
    create_experts(dir.path, total, {{0, 'A'}, {f24.bytes, 'B'}, {2 * f24.bytes, 'C'}});

    // Private control first (no share group in the environment yet): cache {0}, spares requested.
    FileExpertSource priv;
    require(priv.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "parity private FileExpertSource::open failed: " + err);
    ExpertCache priv_cache;
    require(priv_cache.open(1, layers, experts, (int64_t) f24.bytes, err), "parity private cache open failed: " + err);
    const int32_t ps0 = priv_cache.admit(0, 0);
    require(ps0 == 0 && priv_cache.fill_slot(ps0, priv.blob(0, 0), nullptr, err, (int64_t) f24.bytes),
            "parity private cache fill failed: " + err);
    priv.set_spares(1);
    require(priv.pin_cache_complement(priv_cache, err, /*pin=*/false, {}, -1, 0),
            "parity private pin_cache_complement failed: " + err);
    require(priv.arena_kind() == ArenaKind::PrivatePacked && !priv.logical_mode(),
            "control must be a private packed replica without the logical mirror");

    const std::string group = "fes_logical_parity_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    ScopedShareEnv env_guard(group);
    FileExpertSource shar;
    require(shar.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "parity shared FileExpertSource::open failed: " + err);
    ExpertCache shar_cache;
    require(shar_cache.open(1, layers, experts, (int64_t) f24.bytes, err), "parity shared cache open failed: " + err);
    const int32_t ss0 = shar_cache.admit(0, 0);
    require(ss0 == 0 && shar_cache.fill_slot(ss0, shar.blob(0, 0), nullptr, err, (int64_t) f24.bytes),
            "parity shared cache fill failed: " + err);
    shar.set_spares(1);
    require(shar.pin_cache_complement(shar_cache, err, /*pin=*/false, {}, -1, 0),
            "parity shared pin_cache_complement failed: " + err);
    require(shar.arena_kind() == ArenaKind::SharedCanonical && shar.logical_mode(),
            "shared replica with spares requested must run the logical mirror");

    const auto in_sync = [&]() {
        for (int64_t e = 0; e < experts; ++e)
            require(shar.has_resident_logical(0, e) == priv.has_resident(0, e),
                    "logical membership diverged from private at expert " + std::to_string(e));
    };
    in_sync();
    uint64_t off_p = 0, off_s = 0;
    const auto take_both = [&](int64_t expert) {
        const bool p = priv.spare_take(0, off_p, expert) != nullptr;
        const bool s = shar.spare_take(0, off_s, expert) != nullptr;
        require(p == s, "spare_take success diverged for expert " + std::to_string(expert));
        return p;
    };
    require(take_both(0), "parity take for expert 0 must succeed");
    require(priv.spare_land(0, 0, off_p) && shar.spare_land(0, 0, off_s), "parity land of expert 0 must succeed");
    in_sync();
    int exhausted = 0;
    while (take_both(0) && exhausted < 64) ++exhausted;   // drain the spare inventory on both replicas together
    require(exhausted >= 1, "parity spare inventory must hold more than the first take");
    in_sync();
    require(priv.spare_release(0, 1) && shar.spare_release(0, 1), "parity release of expert 1 must succeed");
    in_sync();
    require(take_both(2), "parity take must reuse the recycled packed slot");
    require(priv.spare_land(0, 1, off_p) && shar.spare_land(0, 1, off_s), "parity land of expert 1 must succeed");
    in_sync();
    require(priv.spare_release(0, 0) && shar.spare_release(0, 0), "parity release of expert 0 must succeed");
    in_sync();
    require(take_both(0), "parity take must reuse the landed spare place");
    priv.spare_return(0, off_p);
    shar.spare_return(0, off_s);
    in_sync();
    require(take_both(0), "parity take after spare_return must succeed");
    priv.spare_return(0, off_p);
    shar.spare_return(0, off_s);
    in_sync();
    // Homes on both replicas: give experts 0 and 1 homes, release 0's home, reclaim frees the same
    // bytes on both (the region stays live for expert 1), membership in sync throughout.
    std::vector<uint8_t*> dst_p, dst_s;
    require(priv.homes_take({{0, 0}, {0, 1}}, err, dst_p), "parity private homes_take failed: " + err);
    require(shar.homes_take({{0, 0}, {0, 1}}, err, dst_s), "parity shared homes_take failed: " + err);
    priv.homes_commit();
    shar.homes_commit();
    in_sync();
    require(priv.home_release(0, 0) && shar.home_release(0, 0), "parity home_release must succeed");
    in_sync();
    require(priv.homes_reclaim() == shar.homes_reclaim(), "parity homes_reclaim must free the same bytes");
    in_sync();
    // Re-land on a freed place (possibly a home place), then reclaim/compact must still agree.
    require(priv.home_release(0, 1) && shar.home_release(0, 1), "parity home_release of expert 1 must succeed");
    in_sync();
    require(take_both(0), "parity take must succeed with home places free");
    require(priv.spare_land(0, 0, off_p) && shar.spare_land(0, 0, off_s),
            "parity land back onto a freed place must succeed");
    in_sync();
    require(priv.homes_reclaim() == shar.homes_reclaim(), "parity reclaim after re-land must match");
    in_sync();
    require(priv.homes_compact() == shar.homes_compact(), "parity homes_compact must match");
    in_sync();

    shar.close();
    priv.close();
    shar_cache.close();
    priv_cache.close();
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

// Canonical backing clears a packed-plan victim quota: the quota reserves prompt-lend primaries
// unbacked in the packed plan, but the canonical region backs every lendable slot, so no expert
// stays reserved and the backed run reaches the whole lent suffix.
void test_shared_canonical_clears_victim_quota() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 8;
    constexpr int64_t embedding = 2048;
    constexpr int64_t feed_forward = 512;
    TempDirectory dir;

    const int t24 = kStqPairTypeBase;
    NativeFmt f24;
    std::string err;
    require(native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for canonical quota test: " + err);

    const uint64_t total = (uint64_t) f24.bytes * (uint64_t) experts;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t24 << ' ' << t24 << " 0 " << f24.bytes << ' ' << t24 << '\n';
    for (int64_t e = 0; e < experts; ++e)
        os << "e 0 " << e << ' ' << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    const bool quota_layout = expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward);
    require(quota_layout, "could not load synthetic v8 layout for canonical quota test: " + err);
    create_experts(dir.path, total);

    const std::string group = "fes_canon_quota_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    ScopedShareEnv env_guard(group);
    FileExpertSource src;
    require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "canonical quota FileExpertSource::open failed: " + err);
    ExpertCache cache;
    require(cache.open(experts, layers, experts, (int64_t) f24.bytes, err), "canonical quota cache open failed: " + err);
    for (int64_t e = 0; e < experts; ++e) {
        const int32_t sl = cache.admit(0, (int32_t) e);
        require(sl >= 0 && cache.fill_slot(sl, src.blob(0, (int32_t) e), nullptr, err, (int64_t) f24.bytes),
                "canonical quota cache fill failed: " + err);
    }
    const std::vector<int64_t> quota{2};
    LoadPlan reads;
    require(src.plan_cache_complement(reads, cache, err, /*pin=*/false, {}, /*lend_from_slot=*/4,
                                      /*headroom_bytes=*/0, /*budget_bytes=*/0, nullptr,
                                      /*allow_empty=*/false, /*peer_start=*/false, &quota,
                                      /*prompt_lend_from=*/4, /*prompt_lend_hi=*/7),
            "canonical quota plan failed: " + err);
    Loader loader;
    require(loader.run(reads, err), "canonical quota loader failed: " + err);
    require(src.finish_complement(loader.unbuffered(), err), "canonical quota finish failed: " + err);
    require(src.arena_kind() == ArenaKind::SharedCanonical,
            "quota fixture must take the canonical shared layout");
    for (int64_t e = 0; e < experts; ++e) {
        require(!src.quota_reserved(0, e),
                "canonical backing must clear the packed-plan victim quota (expert " + std::to_string(e) + ")");
        require(src.has_resident(0, (int32_t) e), "canonical layout must back every expert");
    }
    require(src.quota_floor_slots() == 0, "canonical backing must clear the quota floor");
    require(src.resident_lent_slots() == 4 && src.resident_backed_top() == src.resident_lent_slots(),
            "canonical backed run must reach the whole lent suffix");
    src.close();
    cache.close();
}

// Canonical over-budget fallback shares packed when adaptive swaps are off: an owner whose full
// canonical arena exceeds its resident budget retries the packed plan as shared packed, and an
// identical attacher attaches to that region instead of holding a private copy.
void test_shared_packed_fallback_sharing() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 64;
    constexpr int64_t embedding = 4096;
    constexpr int64_t feed_forward = 1024;
    TempDirectory dir;

    const int t24 = kStqPairTypeBase;
    NativeFmt f24;
    std::string err;
    require(native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for packed fallback test: " + err);
    const uint64_t blob = f24.bytes;
    const uint64_t total = blob * (uint64_t) experts;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t24 << ' ' << t24 << " 0 " << blob << ' ' << t24 << '\n';
    for (int64_t e = 0; e < experts; ++e)
        os << "e 0 " << e << ' ' << t24 << ' ' << t24 << ' ' << t24 << ' ' << blob << '\n';
    const bool fallback_layout = expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward);
    require(fallback_layout, "could not load synthetic v8 layout for packed fallback test: " + err);
    create_experts(dir.path, total, {{63 * blob, 'Z'}});

    // The budget the plan derives from RAM must land between the packed complement (one expert)
    // and the canonical region (every expert): aim at half the canonical size via headroom.
    basalt::platform::HostMemory hm;
    require(basalt::platform::host_available_memory(hm), "packed fallback test: no host memory reading");
    const uint64_t reserve = basalt::platform::ram_reserve();
    const uint64_t usable = basalt::platform::ram_usable(hm, reserve, false);
    const uint64_t target = 32 * blob;
    if (usable <= target + reserve) return;   // the replica lambda re-reads at pin time to size its headroom

    const std::string group = "fes_packed_fallback_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    ScopedShareEnv env_guard(group);

    auto replica = [&](FileExpertSource& src, ExpertCache& cache, const char* who) {
        const bool src_open = src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err);
        require(src_open, std::string(who) + " FileExpertSource::open failed: " + err);
        const bool cache_open = cache.open(experts - 1, layers, experts, (int64_t) blob, err);
        require(cache_open, std::string(who) + " cache open failed: " + err);
        for (int64_t e = 0; e < experts - 1; ++e) {
            const int32_t sl = cache.admit(0, (int32_t) e);
            require(sl >= 0 && cache.fill_slot(sl, src.blob(0, (int32_t) e), nullptr, err, (int64_t) blob),
                    std::string(who) + " cache fill failed: " + err);
        }
        // Size the headroom from a reading taken here, after the fills above: pin_cache_complement derives its
        // budget from its own live reading, and the fills' pinned buffers (plus any other load) move available RAM
        // by far more than the packed complement between a reading taken before them and the pin's. Reading here
        // keeps the two readings the same allocation apart, so the budget lands at the target on purpose.
        basalt::platform::HostMemory hm_now;
        require(basalt::platform::host_available_memory(hm_now), "packed fallback test: no host memory reading at pin");
        const uint64_t usable_now = basalt::platform::ram_usable(hm_now, reserve, false);
        require(usable_now > target + reserve, "packed fallback test: RAM dropped below the aimed budget at pin");
        const uint64_t headroom_now = reserve + (usable_now - target);
        const bool pinned =
            src.pin_cache_complement(cache, err, /*pin=*/false, {}, -1, headroom_now, /*budget_bytes=*/0);
        require(pinned, std::string(who) + " pin_cache_complement failed: " + err);
    };

    FileExpertSource owner, attacher;
    ExpertCache owner_cache, attacher_cache;
    replica(owner, owner_cache, "fallback owner");
    require(owner.arena_kind() == ArenaKind::SharedPacked,
            "canonical over-budget fallback must retry as shared packed");
    require(owner.complement_shared() && !owner.complement_shared_attached(),
            "packed fallback owner must own the shared packed region");
    require(owner.has_resident(0, experts - 1) && owner.resident_blob(0, experts - 1)[0] == 'Z',
            "packed fallback owner must hold the packed complement bytes");
    owner_cache.close();   // the plan is pinned; free the VRAM for the attacher's cache
    replica(attacher, attacher_cache, "fallback attacher");
    require(attacher.arena_kind() == ArenaKind::SharedPacked && attacher.complement_shared_attached(),
            "packed fallback attacher must attach to the shared packed region");
    require(attacher.has_resident(0, experts - 1) && attacher.resident_blob(0, experts - 1)[0] == 'Z',
            "packed fallback attacher must read the owner's packed bytes");
    attacher.close();
    attacher_cache.close();
    owner.close();
}

// Canonical attachment with an empty packed complement: a replica whose cache already holds
// every expert (packed bytes 0) and whose RAM budget backs no lend slot locally still attaches
// to the owner's canonical region, so its prompt-lend slots are RAM-backed at no local cost.
void test_shared_canonical_lend_only_attach() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 8;
    constexpr int64_t embedding = 2048;
    constexpr int64_t feed_forward = 512;
    TempDirectory dir;

    const int t24 = kStqPairTypeBase;
    NativeFmt f24;
    std::string err;
    require(native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for lend-only attach test: " + err);
    const uint64_t total = (uint64_t) f24.bytes * (uint64_t) experts;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t24 << ' ' << t24 << " 0 " << f24.bytes << ' ' << t24 << '\n';
    for (int64_t e = 0; e < experts; ++e)
        os << "e 0 " << e << ' ' << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    const bool lend_layout = expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward);
    require(lend_layout, "could not load synthetic v8 layout for lend-only attach test: " + err);
    create_experts(dir.path, total);

    const std::string group = "fes_canon_lend_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    ScopedShareEnv env_guard(group);

    FileExpertSource owner, attacher;
    require(owner.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "lend-only owner FileExpertSource::open failed: " + err);
    require(attacher.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "lend-only attacher FileExpertSource::open failed: " + err);
    ExpertCache owner_cache, attacher_cache;
    require(owner_cache.open(6, layers, experts, (int64_t) f24.bytes, err),
            "lend-only owner cache open failed: " + err);
    for (int64_t e = 0; e < 6; ++e) {
        const int32_t sl = owner_cache.admit(0, (int32_t) e);
        require(sl >= 0 && owner_cache.fill_slot(sl, owner.blob(0, (int32_t) e), nullptr, err, (int64_t) f24.bytes),
                "lend-only owner cache fill failed: " + err);
    }
    const bool owner_pinned = owner.pin_cache_complement(owner_cache, err, /*pin=*/false, {}, -1, 0, 0);
    require(owner_pinned, "lend-only owner pin failed: " + err);
    require(owner.arena_kind() == ArenaKind::SharedCanonical && owner.complement_shared() &&
                !owner.complement_shared_attached(),
            "lend-only fixture must start from a canonical owner");
    require(attacher_cache.open(experts, layers, experts, (int64_t) f24.bytes, err),
            "lend-only attacher cache open failed: " + err);
    for (int64_t e = 0; e < experts; ++e) {
        const int32_t sl = attacher_cache.admit(0, (int32_t) e);
        require(sl >= 0 && attacher_cache.fill_slot(sl, attacher.blob(0, (int32_t) e), nullptr, err, (int64_t) f24.bytes),
                "lend-only attacher cache fill failed: " + err);
    }
    // No packed complement (every expert resident) and no local room (headroom swamps the budget):
    // only the canonical attach can back the lent slots.
    const bool attacher_pinned = attacher.pin_cache_complement(attacher_cache, err, /*pin=*/false, {},
                                                               /*lend_from_slot=*/4, (uint64_t) 1 << 62, 0);
    require(attacher_pinned, "lend-only attacher pin failed: " + err);
    require(attacher.arena_kind() == ArenaKind::SharedCanonical && attacher.complement_shared_attached(),
            "lend-only attacher must attach to the canonical region");
    require(attacher.resident_lent_slots() == 4 && attacher.resident_backed_top() == 4,
            "lend-only attacher must see its lent slots backed through the shared region");
    for (int64_t e = 0; e < experts; ++e)
        require(attacher.has_resident(0, (int32_t) e), "lend-only attacher must resolve every expert");
    attacher.close();
    attacher_cache.close();
    owner.close();
    owner_cache.close();
}
