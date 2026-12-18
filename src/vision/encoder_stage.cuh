// Weight staging for CudaEncoder::Impl inside basalt::vision.
#pragma once

inline bool CudaEncoder::Impl::stage(const Mmproj& m, bool pinned, std::string& e, bool stream_layers) {
    streamable = false;
    layerwise = false;
    const Hparams& h = m.hp();
    cls = m.find("v.class_embd") != nullptr;
    pool = m.find("mm.input_projection.weight") != nullptr;
    K = pool ? h.merge : 2;
    if (pool && (K < 2 || h.rope_theta <= 0.f)) {
        e = "unexpected projector hyper-parameters";
        return false;
    }
    if (cls) {
        E = 1024; F = 4096; D = 64; DP = 64; patch = 20; PV = 3 * 20 * 20;
        for (int c = 0; c < 3; ++c) {
            norm.clip_mean[c] = vision::kClipMean[c];
            norm.clip_std[c] = vision::kClipStd[c];
            norm.mean[c] = h.mean[c];
            norm.std[c] = h.std[c];
        }
    }
    if (h.embd != E || h.heads != H || h.ffn != F || h.patch != patch || h.merge != K || h.layers < 1) {
        e = "unexpected projector hyper-parameters";
        return false;
    }
    if (cls) return stage_cls(m, pinned, e);
    if (pool) return stage_pool(m, pinned, e);
    hy4 = m.projector() == "hy_v4_flash";
    if (hy4) {
        const TensorRef* pt = m.find("v.position_embd.weight");
        const int64_t rows = pt && pt->ne.size() == 2 && pt->ne[0] == E ? pt->ne[1] : 0;
        edge = (int) std::lround(std::sqrt((double) rows));
        if (edge < 2 || (int64_t) edge * edge != rows) {
            e = "the position table of the projector is not a square grid";
            return false;
        }
    }
    layers = h.layers;
    proj = h.proj;
    eps = h.eps;
    size_t cur = 0;
    auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
    o_wpatch = take((size_t) E * 768 * 4);
    o_wpatch2 = take(hy4 ? 0 : (size_t) E * 1536 * 4);
    o_bpatch = take((size_t) E * 4);
    o_pos = take((size_t) E * (hy4 ? (size_t) edge * edge : 2304) * 4);
    o_postw = take((size_t) E * 4);
    o_postb = take(hy4 ? 0 : (size_t) E * 4);
    o_newline = take(hy4 ? (size_t) proj * 4 : 0);
    o_bm0 = take((size_t) 4 * E * 4);
    o_bm2 = take((size_t) proj * 4);
    o_wm0 = take((size_t) 4 * E * 4 * E * 2);
    o_wm2 = take((size_t) 4 * E * proj * 2);
    o_layers = cur;
    LO.assign(layers, {});
    for (LayerOff& y : LO) {
        y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
        y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take((size_t) F * 4); y.bdown = take(E * 4);
        y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
        y.wup = take((size_t) F * E * 2); y.wdown = take((size_t) E * F * 2);
    }
    layer_bytes = (cur - o_layers) / (size_t) layers;
    wbytes = cur;
    if (!alloc_image(pinned, e)) return false;
    // Async host-to-device copies overlap kernels only from actual page-locked memory. A failed pin request uses
    // the resident layout, whose one upload remains correct from pageable memory.
    streamable = stream_layers && image_pinned && !hy4 && layers > 2;
    std::memset(image, 0, wbytes);
    std::string er;
    bool ok = true;
    auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
        const auto* t = m.need(n, type, count, er);
        if (!t) { ok = false; return; }
        #if defined(BASALT_VISION_SM75)
                    if (type == 30 && esize == 2) {   // the pack stores the projector's matrices as BF16; sm_75 reads F16
                        const uint16_t* src = (const uint16_t*) t->data;
                        uint16_t* dst = (uint16_t*) (image + off);
                        for (int64_t i = 0; i < count; ++i) {
                            const uint32_t u = (uint32_t) src[i] << 16;
                            float f;
                            std::memcpy(&f, &u, 4);
                            dst[i] = __half_as_ushort(__float2half_rn(f));
                        }
                        return;
                    }
        #endif
        std::memcpy(image + off, t->data, (size_t) count * esize);
    };
    auto f32 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); };
    auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
    if (hy4) {
        f32(o_wpatch, "v.patch_embd.weight", (int64_t) E * 768);
        f32(o_newline, "v.image_newline", proj);
    } else {
        const auto* w0 = m.need("v.patch_embd.weight", 0, (int64_t) E * 768, er);
        const auto* w1 = m.need("v.patch_embd.weight.1", 0, (int64_t) E * 768, er);
        if (w0 && w1) {
            float* w = (float*) (image + o_wpatch);
            for (size_t i = 0; i < (size_t) E * 768; ++i) w[i] = ((const float*) w0->data)[i] + ((const float*) w1->data)[i];
            // a video group's taps apart: per channel, tap 0's 256 weights then tap 1's
            float* w2 = (float*) (image + o_wpatch2);
            for (size_t e = 0; e < (size_t) E; ++e)
                for (size_t c = 0; c < 3; ++c) {
                    std::memcpy(w2 + e * 1536 + c * 512, (const float*) w0->data + e * 768 + c * 256, 256 * sizeof(float));
                    std::memcpy(w2 + e * 1536 + c * 512 + 256, (const float*) w1->data + e * 768 + c * 256, 256 * sizeof(float));
                }
        } else ok = false;
    }
    f32(o_bpatch, "v.patch_embd.bias", E);
    f32(o_pos, "v.position_embd.weight", hy4 ? (int64_t) E * edge * edge : (int64_t) E * 2304);
    if (hy4) {
        f32(o_postw, "mm.pre_norm.weight", E);
    } else {
        f32(o_postw, "v.post_ln.weight", E);
        f32(o_postb, "v.post_ln.bias", E);
    }
    f32(o_bm0, "mm.0.bias", 4 * E);
    f32(o_bm2, "mm.2.bias", proj);
    if (hy4) {   // F32 convolutions in the file: the merge product's columns in merge order, bf16
        if (!hy4::merge_matrix(m, E, (uint16_t*) (image + o_wm0), er) || !hy4::out_matrix(m, E, proj, (uint16_t*) (image + o_wm2), er)) ok = false;
    } else {
        b16(o_wm0, "mm.0.weight", (int64_t) 4 * E * 4 * E);
        b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
    }
    for (int l = 0; ok && l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const LayerOff& y = LO[l];
        f32(y.ln1w, p + "ln1.weight", E); f32(y.ln1b, p + "ln1.bias", E);
        f32(y.ln2w, p + "ln2.weight", E); f32(y.ln2b, p + "ln2.bias", E);
        f32(y.bo, p + "attn_out.bias", E);
        f32(y.bup, p + "ffn_up.bias", F); f32(y.bdown, p + "ffn_down.bias", E);
        if (hy4) {   // q, k and v are three tensors in the file, one product here
            static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
            for (int i = 0; i < 3; ++i) {
                f32(y.bqkv + (size_t) i * E * 4, p + qkv[i] + ".bias", E);
                b16(y.wqkv + (size_t) i * E * E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
            }
        } else {
            f32(y.bqkv, p + "attn_qkv.bias", 3 * E);
            b16(y.wqkv, p + "attn_qkv.weight", (int64_t) 3 * E * E);
        }
        b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
        b16(y.wup, p + "ffn_up.weight", (int64_t) F * E); b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
    }
    if (!ok) { e = er; release_image(); return false; }
    return true;
}

// The class-token tower's weight image: the patch product and every matrix bf16 (the file's F32 patch convolution holds
// bf16 values), the class token and its position summed, the merge products' missing biases as zeros.
inline bool CudaEncoder::Impl::stage_cls(const Mmproj& m, bool pinned, std::string& e) {
    const Hparams& h = m.hp();
    const TensorRef* pt = m.find("v.position_embd.weight");
    const int64_t rows = pt && pt->ne.size() == 2 && pt->ne[0] == E ? pt->ne[1] : 0;
    edge = (int) std::lround(std::sqrt((double) rows));
    if (edge < 2 || (int64_t) edge * edge != rows) {
        e = "the position table of the projector is not a square grid";
        return false;
    }
    layers = h.layers;
    proj = h.proj;
    eps = h.eps;
    size_t cur = 0;
    auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
    o_wpatch16 = take((size_t) E * PV * 2);
    o_pos = take((size_t) E * edge * edge * 4);
    o_cls = take((size_t) E * 4);
    o_postw = take((size_t) E * 4);   // the pre-norm
    o_postb = take((size_t) E * 4);
    o_bm0 = take((size_t) 4 * E * 4);
    o_bm2 = take((size_t) proj * 4);
    o_wm0 = take((size_t) 4 * E * 4 * E * 2);
    o_wm2 = take((size_t) 4 * E * proj * 2);
    LO.assign(layers, {});
    for (LayerOff& y : LO) {
        y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
        y.ls1 = take(E * 4); y.ls2 = take(E * 4);
        y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take((size_t) F * 4); y.bdown = take(E * 4);
        y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
        y.wup = take((size_t) F * E * 2); y.wdown = take((size_t) E * F * 2);
    }
    wbytes = cur;
    if (!alloc_image(pinned, e)) return false;
    std::memset(image, 0, wbytes);   // the merge products' biases stay zero
    std::string er;
    bool ok = true;
    auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
        const auto* t = m.need(n, type, count, er);
        if (!t) { ok = false; return; }
        #if defined(BASALT_VISION_SM75)
                    if (type == 30 && esize == 2) {   // the pack stores the projector's matrices as BF16; sm_75 reads F16
                        const uint16_t* src = (const uint16_t*) t->data;
                        uint16_t* dst = (uint16_t*) (image + off);
                        for (int64_t i = 0; i < count; ++i) {
                            const uint32_t u = (uint32_t) src[i] << 16;
                            float f;
                            std::memcpy(&f, &u, 4);
                            dst[i] = __half_as_ushort(__float2half_rn(f));
                        }
                        return;
                    }
        #endif
        std::memcpy(image + off, t->data, (size_t) count * esize);
    };
    auto f32 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); };
    auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
    if (const auto* w = m.need("v.patch_embd.weight", 0, (int64_t) E * PV, er)) {   // [E][3][patch][patch]: channel, row, column
        uint16_t* d = (uint16_t*) (image + o_wpatch16);
        for (int64_t i = 0; i < (int64_t) E * PV; ++i) d[i] = hy4::bf16_of(((const float*) w->data)[i]);
    } else ok = false;
    f32(o_pos, "v.position_embd.weight", (int64_t) E * edge * edge);
    {
        const auto* a = m.need("v.class_embd", 0, E, er);
        const auto* b = m.need("v.class_position_embd.weight", 0, E, er);
        if (a && b) {
            float* d = (float*) (image + o_cls);
            for (int i = 0; i < E; ++i) d[i] = ((const float*) a->data)[i] + ((const float*) b->data)[i];
        } else ok = false;
    }
    f32(o_postw, "v.pre_ln.weight", E);
    f32(o_postb, "v.pre_ln.bias", E);
    b16(o_wm0, "mm.1.weight", (int64_t) 4 * E * 4 * E);
    b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
    for (int l = 0; ok && l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const LayerOff& y = LO[l];
        f32(y.ln1w, p + "ln1.weight", E); f32(y.ln1b, p + "ln1.bias", E);
        f32(y.ln2w, p + "ln2.weight", E); f32(y.ln2b, p + "ln2.bias", E);
        f32(y.ls1, p + "ls1.weight", E); f32(y.ls2, p + "ls2.weight", E);
        static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
        for (int i = 0; i < 3; ++i) {
            f32(y.bqkv + (size_t) i * E * 4, p + qkv[i] + ".bias", E);
            b16(y.wqkv + (size_t) i * E * E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
        }
        f32(y.bo, p + "attn_out.bias", E);
        b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
        f32(y.bup, p + "ffn_up.bias", F); f32(y.bdown, p + "ffn_down.bias", E);
        b16(y.wup, p + "ffn_up.weight", (int64_t) F * E); b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
    }
    if (!ok) { e = er; release_image(); return false; }
    return true;
}

// The pooled tower's weight image: the patch product and every matrix bf16 (the file's F32 patch convolution holds bf16
// values), q, k and v one product, the gate and up products one, the norms and the position tables F32.
inline bool CudaEncoder::Impl::stage_pool(const Mmproj& m, bool pinned, std::string& e) {
    const Hparams& h = m.hp();
    const TensorRef* pt = m.find("v.position_embd.weight");
    tables = pt && pt->ne.size() == 3 && pt->ne[0] == E && pt->ne[2] == 2 ? (int) pt->ne[1] : 0;
    if (tables < 1) {
        e = "the position tables of the projector are not two tables of its width";
        return false;
    }
    layers = h.layers;
    proj = h.proj;
    eps = h.eps;
    theta = h.rope_theta;
    size_t cur = 0;
    auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
    o_wpatch16 = take((size_t) E * PV * 2);
    o_pos = take((size_t) 2 * tables * E * 4);
    o_stdb = take((size_t) E * 4);
    o_stds = take((size_t) E * 4);
    o_wm2 = take((size_t) E * proj * 2);
    o_layers = cur;
    LO.assign(layers, {});
    for (LayerOff& y : LO) {
        y.ln1w = take(E * 4); y.apost = take(E * 4); y.ln2w = take(E * 4); y.fpost = take(E * 4);
        y.qn = take(D * 4); y.kn = take(D * 4);
        y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
        y.wup = take((size_t) 2 * F * E * 2); y.wdown = take((size_t) E * F * 2);
    }
    layer_bytes = (cur - o_layers) / (size_t) layers;
    pinned = true;   // the layers stream from here
    wbytes = cur;
    if (!alloc_image(pinned, e)) return false;
    std::memset(image, 0, wbytes);
    std::string er;
    bool ok = true;
    auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
        const auto* t = m.need(n, type, count, er);
        if (!t) { ok = false; return; }
        #if defined(BASALT_VISION_SM75)
                    if (type == 30 && esize == 2) {   // the pack stores the projector's matrices as BF16; sm_75 reads F16
                        const uint16_t* src = (const uint16_t*) t->data;
                        uint16_t* dst = (uint16_t*) (image + off);
                        for (int64_t i = 0; i < count; ++i) {
                            const uint32_t u = (uint32_t) src[i] << 16;
                            float f;
                            std::memcpy(&f, &u, 4);
                            dst[i] = __half_as_ushort(__float2half_rn(f));
                        }
                        return;
                    }
        #endif
        std::memcpy(image + off, t->data, (size_t) count * esize);
    };
    auto f32 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); };
    auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
    if (const auto* w = m.need("v.patch_embd.weight", 0, (int64_t) E * PV, er)) {   // [E][3][patch][patch]: channel, row, column
        uint16_t* d = (uint16_t*) (image + o_wpatch16);
        for (int64_t i = 0; i < (int64_t) E * PV; ++i) d[i] = hy4::bf16_of(((const float*) w->data)[i]);
    } else ok = false;
    f32(o_pos, "v.position_embd.weight", (int64_t) 2 * tables * E);
    f32(o_stdb, "v.std_bias", E);
    f32(o_stds, "v.std_scale", E);
    b16(o_wm2, "mm.input_projection.weight", (int64_t) E * proj);
    for (int l = 0; ok && l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const LayerOff& y = LO[l];
        f32(y.ln1w, p + "ln1.weight", E); f32(y.apost, p + "attn_post_norm.weight", E);
        f32(y.ln2w, p + "ln2.weight", E); f32(y.fpost, p + "ffn_post_norm.weight", E);
        f32(y.qn, p + "attn_q_norm.weight", D); f32(y.kn, p + "attn_k_norm.weight", D);
        static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
        for (int i = 0; i < 3; ++i) b16(y.wqkv + (size_t) i * E * E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
        b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
        b16(y.wup, p + "ffn_gate.weight", (int64_t) F * E);
        b16(y.wup + (size_t) F * E * 2, p + "ffn_up.weight", (int64_t) F * E);
        b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
    }
    if (!ok) { e = er; release_image(); return false; }
    return true;
}
