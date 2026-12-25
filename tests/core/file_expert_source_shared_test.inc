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

    // Static owner creates an immutable shared complement.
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

    // A replica with adaptive swap places still needs a private, mutable complement.
    FileExpertSource adaptive;
    require(adaptive.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "adaptive FileExpertSource::open failed: " + err);
    adaptive.set_spares(1);
    require(adaptive.pin_cache_complement(cache, err, /*pin=*/false, {}, -1, 0),
            "adaptive pin_cache_complement failed: " + err);
    require(!adaptive.complement_shared() && adaptive.spares_free() > 0,
            "adaptive complement must keep its private spare places");
    require(adaptive.spare_release(0, 1), "adaptive replica must be able to release its private slot");
    require(owner.blob(0, 1)[0] == 'B' && attacher.blob(0, 1)[0] == 'B',
            "adaptive replica must leave the shared bytes untouched");

    adaptive.close();
    attacher.close();
    owner.close();
    cache.close();
}
