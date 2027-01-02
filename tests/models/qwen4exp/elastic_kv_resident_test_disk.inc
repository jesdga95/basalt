// tests/models/qwen4exp/elastic_kv_resident_test_disk.inc - test_kv_disk_elastic() extracted from elastic_kv_resident_test.cpp.

void test_kv_disk_elastic(const char* name, bool int8) {
    const ModelGeometry g = tiny_qsa_geometry();
    const int64_t K = g.n_expert_used;
    const uint64_t gran = KvArena::map_granularity();
    const int64_t resident = 20480;
    const int64_t floor_cells = 4096;
    const int64_t min_multi_gran = (int64_t) ((4 * gran) / 128);
    const int64_t max_cells = std::max<int64_t>(65536, ((min_multi_gran + 4095) / 4096) * 4096);
    const int64_t grown_cells = std::max<int64_t>(40000, max_cells * 3 / 4);

    const auto dir = std::filesystem::temp_directory_path() / ("basalt_elastic_kv_disk_" + std::string(name));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    std::vector<float> ref_cos((size_t) max_cells * (size_t) (g.n_rot / 2));
    std::vector<float> ref_sin((size_t) max_cells * (size_t) (g.n_rot / 2));
    basalt::kernels::build_rope_table((int) g.n_rot, basalt::kernels::rope_scaling(), (int) max_cells,
                                      ref_cos.data(), ref_sin.data());

    qsa_set_kv_int8(int8);
    qsa_set_kv_fp4(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_k8v5(false);
    qsa_set_kv_resident(resident);
    qsa_set_kv_disk_dir(dir.string());
    qsa_set_kv_elastic(floor_cells);

    SessionState ss;
    void* sbuf = nullptr;
    const uint64_t sbytes = session_bytes(g, max_cells, K, 0, g.n_layers);
    check(sbytes < session_bytes(g, max_cells, K, 0, g.n_layers, false), "kv_disk elastic: fixed bytes omit idx_pooled+RoPE");
    cuda_check(cudaMalloc(&sbuf, sbytes), "kv_disk elastic: cudaMalloc");
    check(session_init(g, max_cells, K, sbuf, ss) > 0, "kv_disk elastic: session_init");

    const QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    check(ss.kv_disk != nullptr && q0.kv_mode == 1 && q0.kv_disk == ss.kv_disk, "kv_disk elastic: disk backing active");
    check(q0.kv_arena != nullptr && q0.kv_group == nullptr && q0.idx_pooled_arena == q0.kv_arena,
          "kv_disk elastic: per-layer VMM arena owns idx_pooled+RoPE");
    check(session_kv_cells(ss) >= floor_cells && session_kv_cells(ss) < max_cells, "kv_disk elastic: starts near floor");
    check_rope_prefix(q0, g.n_rot, floor_cells, ref_cos, ref_sin, "kv_disk elastic: RoPE matches at floor");

    // Exact parity between planner size_sessions / kv_disk_bytes and live allocations.
    basalt::models::qwen4exp::Options opt;
    opt.serve = true;
    opt.batch = 1;
    opt.kv = int8 ? "int8" : "fp16";
    opt.kv_resident = resident;
    opt.kv_disk = dir.string();
    basalt::model::CardMemory plan_card{};
    const uint64_t plan_tail = basalt::models::qwen4exp::generate::size_sessions(
        plan_card, opt, g, nullptr, 8, max_cells, floor_cells, 0);
    const uint64_t live_startup = sbytes + session_kv_mapped_bytes(ss);
    const uint64_t live_full = sbytes + session_kv_bytes_for(ss, max_cells);
    check(plan_card.kv == live_startup && plan_card.kv_full == live_full &&
              plan_tail == session_kv_grow_bytes(ss, max_cells),
          "kv_disk elastic: size_sessions startup/full/tail match live allocations");
    const basalt::kernels::QsaShapes sh = qsa_shapes(g);
    const basalt::kernels::KvDiskBytes dplan = basalt::kernels::kv_disk_bytes(
        sh, (int) ss.qsa_alloc, ss.kv_disk->max_blocks(), ss.kv_disk->staging_blocks(),
        int8 ? basalt::kernels::kKvInt8 : basalt::kernels::kKvF16);
    const basalt::kernels::KvDiskBytes dact = ss.kv_disk->actual_bytes();
    check(dplan.pinned == dact.pinned && dplan.pageable == dact.pageable && dplan.vram == dact.vram,
          "kv_disk elastic: kv_disk_bytes matches actual_bytes");

    // Grow, flush a committed disk range, zero (which rewinds disk + resets map), shrink to floor & 0, and regrow.
    std::string err;
    check(session_kv_map(ss, grown_cells, err), "kv_disk elastic: grow past resident window");
    check_rope_prefix(q0, g.n_rot, grown_cells, ref_cos, ref_sin, "kv_disk elastic: RoPE matches after grow");
    check(ss.kv_disk->flush_all_layers(32, err) && ss.kv_disk->flushed_blocks(0) == 32,
          "kv_disk elastic: flush_all_layers succeeds after grow");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "kv_disk elastic: session_zero after grow");
    check(ss.kv_disk->flushed_blocks(0) == 0 && !ss.kv_disk->has_error(),
          "kv_disk elastic: session_zero resets disk flushed blocks cleanly");
    check_map_reset(q0, "kv_disk elastic: map reset after session_zero");

    const uint64_t mapped_grown = session_kv_mapped_bytes(ss);
    check(session_kv_unmap(ss, floor_cells, err) && session_kv_mapped_bytes(ss) < mapped_grown,
          "kv_disk elastic: shrink back to floor frees VRAM");
    check(session_kv_unmap(ss, 0, err) && session_kv_cells(ss) == 0, "kv_disk elastic: unmap to 0");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "kv_disk elastic: session_zero at 0 cells");
    check(session_kv_map(ss, grown_cells, err), "kv_disk elastic: regrow from 0");
    check_rope_prefix(q0, g.n_rot, grown_cells, ref_cos, ref_sin, "kv_disk elastic: RoPE repopulated after 0->grow");
    check(ss.kv_disk->flush_all_layers(16, err) && ss.kv_disk->flushed_blocks(0) == 16 && !ss.kv_disk->has_error(),
          "kv_disk elastic: disk backing stays healthy after shrink/0/regrow cycle");
    check(slot_state_remap(ss, err) && ss.kv_disk->flushed_blocks(0) == 0 && !ss.kv_disk->has_error(),
          "kv_disk elastic: slot_state_remap resets map and rewinds disk flushed blocks");
    check_map_reset(q0, "kv_disk elastic: map reset after slot_state_remap");

    session_release(ss);
    delete[] ss.qsa_states;
    cuda_check(cudaFree(sbuf), "kv_disk elastic: cudaFree");
    qsa_set_kv_disk_dir("");
    qsa_set_kv_elastic(0);
    qsa_set_kv_resident(0);
    qsa_set_kv_int8(false);
    std::filesystem::remove_all(dir, ec);
    std::printf("  kv_disk_%-4s ok\n", name);
}

void test_kv_disk_shared_multi_slot_elastic(int dev) {
    const ModelGeometry g = tiny_qsa_geometry();
    const int64_t K = g.n_expert_used, resident = 36864, floor_cells = 4096;
    const uint64_t gran = KvArena::map_granularity();
    const int64_t max_cells = std::max<int64_t>(65536, (((int64_t) ((4 * gran) / 128) + 4095) / 4096) * 4096);
    const int64_t grown_cells = std::max<int64_t>(40000, max_cells * 3 / 4);
    const auto dir = std::filesystem::temp_directory_path() / "basalt_elastic_kv_disk_shared_ms";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    qsa_set_kv_int8(true); qsa_set_kv_fp4(false); qsa_set_kv_hybrid(false); qsa_set_kv_k8v5(false);
    qsa_set_kv_shared_slots(2); qsa_set_kv_resident(resident); qsa_set_kv_disk_dir(dir.string()); qsa_set_kv_elastic(floor_cells);

    SessionState ss;
    void* sbuf = nullptr;
    const uint64_t sbytes = session_bytes(g, max_cells, K, 0, g.n_layers);
    cuda_check(cudaMalloc(&sbuf, sbytes), "kv_disk shared elastic: cudaMalloc");
    check(session_init(g, max_cells, K, sbuf, ss) > 0 && ss.kv_disk != nullptr && ss.kv_disk->n_slots() == 2,
          "kv_disk shared elastic: 2-slot session_init");

    std::string err;
    const uint64_t slot_b = slot_state_bytes(g, max_cells, 0, g.n_layers);
    KvArena* lazy = new KvArena();
    check(lazy->open({slot_b}, 1, max_cells, err), "kv_disk shared elastic: lazy KvArena open");
    SessionState slot1;
    qsa_set_kv_lazy(true);
    check(slot_state_init(g, max_cells, K, lazy->array(0), slot1, ss, 0, g.n_layers, 1) > 0, "kv_disk shared elastic: slot1 init");
    qsa_set_kv_lazy(false);
    slot1.kv_extra.push_back(lazy);
    check(slot1.kv_disk == ss.kv_disk && slot1.kv_disk_slot == 1 && session_kv_mapped_bytes(slot1) == 0,
          "kv_disk shared elastic: slot1 borrows disk and starts at 0 VRAM");

    basalt::models::qwen4exp::Options opt;
    opt.serve = true; opt.batch = 2; opt.kv = "int8"; opt.kv_resident = resident; opt.kv_disk = dir.string();
    basalt::model::CardMemory plan_card{};
    const uint64_t plan_tail = basalt::models::qwen4exp::generate::size_sessions(plan_card, opt, g, nullptr, 8, max_cells, floor_cells, 1);
    check(plan_card.kv == sbytes + session_kv_mapped_bytes(ss) && plan_card.kv_full == sbytes + session_kv_bytes_for(ss, max_cells) &&
              plan_tail == session_kv_grow_bytes(ss, max_cells) + session_kv_grow_bytes(slot1, max_cells),
          "kv_disk shared elastic: size_sessions matches 2-slot live allocations");
    const auto dplan = basalt::kernels::kv_disk_bytes(qsa_shapes(g), (int) ss.qsa_alloc, ss.kv_disk->max_blocks(),
                                                      ss.kv_disk->staging_blocks(), basalt::kernels::kKvInt8, 2);
    const auto dact = ss.kv_disk->actual_bytes();
    check(dplan.pinned == dact.pinned && dplan.pageable == dact.pageable && dplan.vram == dact.vram,
          "kv_disk shared elastic: kv_disk_bytes matches actual_bytes for 2 slots");

    // Slot 0 flushes blocks; admitting, unmapping, and re-admitting slot 1 must not disturb slot 0.
    check(ss.kv_disk->flush_slot_layers(0, 24, err) && ss.kv_disk->flushed_blocks(0) == 24, "kv_disk shared elastic: slot 0 flush");
    bool fresh = false;
    check(admit_and_remap(slot1, grown_cells, dev, &fresh, err) && fresh &&
              ss.kv_disk->flushed_blocks(0) == 24 && ss.kv_disk->flushed_blocks(2) == 0,
          "kv_disk shared elastic: slot 1 admit preserves slot 0 disk state");
    check(ss.kv_disk->flush_slot_layers(1, 16, err) && ss.kv_disk->flushed_blocks(2) == 16, "kv_disk shared elastic: slot 1 flush");
    check(session_kv_unmap(slot1, 0, err) && session_kv_mapped_bytes(slot1) == 0, "kv_disk shared elastic: slot 1 unmap to 0");
    check(admit_and_remap(slot1, floor_cells, dev, &fresh, err) && fresh &&
              ss.kv_disk->flushed_blocks(0) == 24 && ss.kv_disk->flushed_blocks(2) == 0,
          "kv_disk shared elastic: slot 1 re-admit resets only slot 1");

    session_release(slot1); delete[] slot1.qsa_states; delete lazy;
    session_release(ss); delete[] ss.qsa_states; cuda_check(cudaFree(sbuf), "kv_disk shared elastic: cudaFree");
    qsa_set_kv_disk_dir(""); qsa_set_kv_shared_slots(1); qsa_set_kv_elastic(0); qsa_set_kv_resident(0); qsa_set_kv_int8(false);
    std::filesystem::remove_all(dir, ec);
    std::printf("  kv_disk_shared_ms ok\n");
}

}  // namespace

