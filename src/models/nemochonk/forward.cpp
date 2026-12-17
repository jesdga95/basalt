#include "nano.hpp"
#include "attention.hpp"
#include "experts.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/row_norm.hpp"

namespace basalt::models::nemochonk {

void mixer(const Block& b, Work* w, DeltaState* state, uint16_t* kv, void* scratch, int capacity,
           int bucket, cudaStream_t stream) {
    using kernels::bf16_gemv_fp32_mmvf;
    using kernels::layernorm_affine_rows;
    auto* streams = &w->streams[0][0];
    read_wide(streams, b.mixer, w->x, stream);
    // The shortcut's input is a separate read before the mixer writes.
    if (b.router) read_wide(streams, b.shortcut, w->skip, stream);
    auto project = [&](Matrix m, float* out, int rows) {
        bf16_gemv_fp32_mmvf(w->x, m, out, width, rows, stream);
    };
    if (state) {
        DeltaWork* d = &w->delta;
        project(b.q, d->q, 3072);
        project(b.k, d->k, 9216);
        project(b.v, d->v, 4608);
        project(b.delta.gate, d->gate, 1536);
        project(b.delta.beta, d->beta, 72);
        project(b.delta.decay, d->decay, 24);
        delta_product(b.delta, d, state, stream);
        bf16_gemv_fp32_mmvf(d->y, b.o, w->update, 1536, width, stream);
    } else {
        AttentionWork* a = &w->mqa;
        project(b.q, a->q, 4096);
        project(b.k, a->k, 256);
        project(b.v, a->v, 256);
        // Keep index keys for the entire prefix even when every position is visible.
        project(b.index.k, a->tmp, 128);
        layernorm_affine_rows(a->tmp, b.index.k_norm, b.index.k_bias, 1, 128, 1.e-6f, a->ik, stream);
        if (bucket > 2048) {
            layernorm_affine_rows(w->x, b.index.q_norm, b.index.q_bias, 1, width, 1.e-6f, a->tmp, stream);
            bf16_gemv_fp32_mmvf(a->tmp, b.index.q, a->iq, width, 512, stream);
            project(b.index.weights, a->iw, 4);
        }
        attention(&w->pos, capacity, bucket, a->q, a->k, a->v, a->iq, a->ik, a->iw, kv, scratch, a->y, stream);
        bf16_gemv_fp32_mmvf(a->y, b.o, w->update, 4096, width, stream);
    }
    write_wide(streams, b.mixer_write, w->update, nullptr, stream);
}

void feed_forward(const Block& b, Work* w, cudaStream_t stream) {
    using kernels::bf16_gemv_fp32_mmvf;
    auto* streams = &w->streams[0][0];
    read_wide(streams, b.ffn, w->x, stream);
    const int hidden = b.router ? 4096 : 12288;
    bf16_gemv_fp32_mmvf(w->x, b.w1, w->hidden, width, hidden, stream);
    clamped_relu2(w->hidden, hidden, stream);
    bf16_gemv_fp32_mmvf(w->hidden, b.w2, w->update, hidden, width, stream);
    if (b.router) {
        bf16_gemv_fp32_mmvf(w->skip, b.router, w->scores, width, expert_count, stream);
        route(w->scores, b.bias, w->ids, w->routing, stream);
        bf16_gemv_fp32_mmvf(w->skip, b.down, w->latent, width, 768, stream);
        experts(b.table, w->ids, w->routing, w->latent, w->mid, w->partial, w->mixture, stream);
        kernels::rms_norm_rows(w->mixture, b.latent_norm, 1, 768, 1.e-5f, w->normed, stream);
        bf16_gemv_fp32_mmvf(w->normed, b.up, w->routed, 768, width, stream);
    }
    write_wide(streams, b.ffn_write, w->update, b.router ? w->routed : nullptr, stream);
}
}  // namespace basalt::models::nemochonk
