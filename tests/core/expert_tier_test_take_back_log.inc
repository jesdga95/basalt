// A reclaim that is short of room writes one info line, for a part that came back and for nothing, for the ext_ and the
// base arena; whole slots write it for a part. Runs last and reports on stdout: stderr is captured in a file and stays redirected.
static bool check_take_back_log(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob) {
    const uint64_t segment = core::vmm::granularity();
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "take-back-log";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data.size());
    spec.diag_tier_ram = kExperts;
    spec.diag_tier_vram = kExperts;
    spec.lend_segment = segment;
    auto fail = [](const char* what, const std::string& text) {
        std::printf("FAIL take-back log: %s: %s\n", what, text.c_str());
        return false;
    };
    float* h_rows = nullptr;
    if (cudaMallocHost((void**) &h_rows, 2 * (size_t) kDim * sizeof(float)) != cudaSuccess) return fail("rows", "no memory");
    const std::unique_ptr<float, cudaError_t (*)(void*)> rows_owner(h_rows, [](void* p) { return cudaFreeHost(p); });
    auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
    // The tier reserves nearly all free memory. On a shared pool the default RAM floor would be charged on top.
    platform::set_ram_reserve(0);
    uint64_t free_b = 0, total_b = 0;
    std::string err;
    if (!core::device_memory(-1, free_b, total_b, err)) return fail("free memory", err);
    core::ExpertTier::Reserve reserve;   // half of the experts in the base arena, the other half beside it
    reserve.copies = free_b - (uint64_t) kLayers * (kExperts / 2) * blob - (uint64_t) kLayers * blob / 2;
    core::LoadPlan plan;
    if (!tier.open(reserve, h_rows, plan, err) || !load_tier(tier, plan, err)) return fail("open", err);
    if (!tier.partial_lend() || tier.ext_live_slots() <= 0) return fail("open", "no lendable ext_ arena");

    // Reclaims with `room` bytes free above the floor (negative: the floor is above the free memory).
    std::vector<log::Parsed> lines;
    const std::string captured = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_take_back.txt", after = captured + ".after";
    auto reclaim = [&](int64_t room) {
        lines.clear();
        if (!core::device_memory(-1, free_b, total_b, err)) return false;
        tier.set_free_floor(std::max<int64_t>(0, (int64_t) free_b - room) >> 20);
        if (!std::freopen(captured.c_str(), "w", stderr)) return false;
        const bool ok = tier.reclaim(err, /*restore=*/true);
        std::fflush(stderr);
        if (!std::freopen(after.c_str(), "w", stderr)) return false;   // let go of the file before reading it
        std::ifstream in(captured);
        for (std::string line; std::getline(in, line);) {
            log::Parsed p;
            if (log::parse(line, p) && p.text.find("takes back") != std::string::npos) lines.push_back(p);
        }
        return ok;
    };
    struct Case {
        const char* text;
        bool bounded;   // a bounded loan: a reclaim without room succeeds and takes nothing
        std::function<bool()> lend;
    };
    const Case cases[] = {
        {"GiB ext lent", true, [&] { return tier.lend_bytes(2 * segment) && tier.ext_live_slots() > 0; }},
        {"GiB lent", true, [&] {
             while (tier.ext_live_slots() > 0)
                 if (!tier.lend_bytes(segment)) return false;
             return tier.lend_bytes(2 * segment) && tier.slots() > 0;
         }},
        {"slots per layer", false, [&] { tier.lend_all(); return tier.slots() == 0; }},
    };
    for (const Case& c : cases) {
        bool seen = false;
        // Tried again: other processes move the free memory between the reading and the reclaim.
        for (int i = 0; i < 20 && !seen; ++i) {
            if (!c.lend()) return fail("no loan", c.text);
            const int64_t left = tier.slots();
            if (c.bounded) {
                if (!reclaim(-(1ll << 30)) || tier.slots() != left) return fail("reclaim without room", err);
                if (lines.size() != 1) return fail("not one line without room", c.text);
                if (lines[0].level != log::Level::info || lines[0].text.find(c.text) == std::string::npos)
                    return fail("not info without room", lines[0].text);
            }
            if (reclaim((int64_t) (segment + segment / 2)))
                for (const log::Parsed& p : lines) {
                    if (p.level != log::Level::info) return fail("not info", p.text);
                    seen = seen || (p.text.find(c.text) != std::string::npos && tier.slots() > left);
                }
            tier.set_free_floor(-1);
            if (!tier.reclaim(err, /*restore=*/true)) return fail("reclaim", err);
        }
        if (!seen) return fail("no line with", c.text);
    }
    return true;
}
