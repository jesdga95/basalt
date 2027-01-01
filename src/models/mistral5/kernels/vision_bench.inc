// Microbench for the vision tower's glue at the release geometry for a 512x512 picture (plan_image: 19x19 cells of
// 28 px -> 532x532 px -> 38x38 patches of 14 px = 1,444 rows, 361 merged rows), W=2048, F=8192, 16 heads x 128.
void bench_vision() {
    int device_id = 0;
    cudaGetDevice(&device_id);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    const int W = 2048, F = 8192, heads = 16, hd = 128, patch = 14;
    const int gx = 38, gy = 38, rows = gx * gy, merged = (gx / 2) * (gy / 2);
    const float theta = 10000.f;
    const int positions = 2 * std::max(gx, gy), tab_half = hd / 2;
    std::printf("bench vision on %s: %dx%d grid (%d patches, %d merged rows), W %d, F %d, %d heads x %d, patch %d\n",
                prop.name, gx, gy, rows, merged, W, F, heads, hd, patch);

    float* d_tab = zeros<float>((size_t) positions * tab_half * 2);
    const double table_us = time_us([&] { v_rope_table(d_tab, positions, tab_half, hd, theta, nullptr); }, 50);
    const double table_bytes = (double) positions * tab_half * 2 * 4;
    std::printf("bench v_rope_table %d positions x %d pairs: %.2f us, %.2f effective GB/s\n", positions, tab_half,
                table_us, table_bytes / (table_us * 1000.));

    float* d_qkv = dev(rnd((size_t) rows * 3 * W, -2, 2, 71));
    uint16_t* d_q = zeros<uint16_t>((size_t) rows * W);
    uint16_t* d_k = zeros<uint16_t>((size_t) rows * W);
    uint16_t* d_v = zeros<uint16_t>((size_t) rows * W);
    const double qkv_us = time_us([&] { v_qkv_rope(d_qkv, rows, gx, heads, hd, d_tab, d_q, d_k, d_v, nullptr); }, 20);
    const double qkv_bytes = (double) rows * 3 * W * 4 + (double) rows * (W / 2) * 8 + (double) rows * 3 * W * 2;
    std::printf("bench v_qkv_rope %d rows x %d heads x %d: %.1f us, %.0f effective GB/s\n", rows, heads, hd, qkv_us,
                qkv_bytes / (qkv_us * 1000.));

    uint16_t* d_out = zeros<uint16_t>((size_t) rows * W);
    const double attn_us = time_us(
        [&] { v_attention(d_q, d_k, d_v, d_out, rows, W, heads, 1.f / std::sqrt((float) hd), nullptr); }, 5);
    const double attn_bytes = (double) 4 * rows * W * 2;
    const double attn_flops = 4.0 * rows * rows * W;
    std::printf("bench v_attention %d rows x %d heads x %d: %.1f us, %.2f TFLOP/s, %.0f effective GB/s\n", rows, heads,
                hd, attn_us, attn_flops / (attn_us * 1e6), attn_bytes / (attn_us * 1000.));

    uint16_t* d_u = zeros<uint16_t>((size_t) rows * W);
    const double unfold_us = time_us([&] { v_unfold2(d_q, gx, gy, W, d_u, nullptr); }, 20);
    const double unfold_bytes = (double) 2 * rows * W * 2;
    std::printf("bench v_unfold2 %d rows x %d: %.1f us, %.0f effective GB/s\n", rows, W, unfold_us,
                unfold_bytes / (unfold_us * 1000.));

    float* d_gu = dev(rnd((size_t) rows * 2 * F, -4, 4, 72));
    uint16_t* d_h = zeros<uint16_t>((size_t) rows * F);
    const double swiglu_us = time_us([&] { v_swiglu(d_gu, rows, F, d_h, nullptr); }, 20);
    const double swiglu_bytes = (double) rows * 2 * F * 4 + (double) rows * F * 2;
    std::printf("bench v_swiglu %d rows x %d: %.1f us, %.0f effective GB/s\n", rows, F, swiglu_us,
                swiglu_bytes / (swiglu_us * 1000.));

    for (void* p : {(void*) d_tab, (void*) d_qkv, (void*) d_q, (void*) d_k, (void*) d_v, (void*) d_out, (void*) d_u,
                    (void*) d_gu, (void*) d_h})
        cudaFree(p);
}
