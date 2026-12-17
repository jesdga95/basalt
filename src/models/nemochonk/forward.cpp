#include "nano.hpp"
#include "attention.hpp"
#include "experts.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/row_norm.hpp"

namespace basalt::models::nemochonk {
namespace {
struct Linear {
    int rows;
    cudaStream_t stream;

    void operator()(const float* x, Matrix m, float* out, int columns, int outputs) const {
        kernels::bf16_gemv_fp32_mmvf_multi(x,columns,m,out,outputs,columns,outputs,rows,stream);
    }
};
}  // namespace

void mixer(const Block& b, Work* w, DeltaState* state, uint16_t* kv, void* scratch, int capacity,
           int bucket, int n, cudaStream_t stream, Verification save, bool fp8) {
    const Linear project_rows{n,stream};
    using kernels::layernorm_affine_rows;
    auto* streams = &w->streams[0][0];
    read_wide(streams, b.mixer, w->x, n, stream);
    // The shortcut's input is a separate read before the mixer writes.
    if (b.router) read_wide(streams, b.shortcut, w->skip, n, stream);
    auto project = [&](Matrix m, float* out, int rows) {
        project_rows(w->x, m, out, width, rows);
    };
    if (state) {
        DeltaWork* d = &w->delta;
        project(b.q, d->q, 3072);
        project(b.k, d->k, 9216);
        project(b.v, d->v, 4608);
        project(b.delta.gate, d->gate, 1536);
        project(b.delta.beta, d->beta, 72);
        project(b.delta.decay, d->decay, 24);
        delta_product(b.delta, d, state, n, stream,save);
        project_rows(d->y, b.o, w->update, 1536, width);
    } else {
        AttentionWork* a = &w->mqa;
        project(b.q, a->q, 4096);
        project(b.k, a->k, 256);
        project(b.v, a->v, 256);
        // Keep index keys for the entire prefix even when every position is visible.
        project(b.index.k, a->tmp, 128);
        layernorm_affine_rows(a->tmp, b.index.k_norm, b.index.k_bias, n, 128, 1.e-6f, a->ik, stream);
        if (bucket > 2048) {
            layernorm_affine_rows(w->x, b.index.q_norm, b.index.q_bias, n, width, 1.e-6f, a->tmp, stream);
            project_rows(a->tmp, b.index.q, a->iq, width, 512);
            project(b.index.weights, a->iw, 4);
        }
        attention(w->pos, capacity, bucket, a->q, a->k, a->v, a->iq, a->ik, a->iw, kv, scratch, a->y, stream, n, fp8);
        project_rows(a->y, b.o, w->update, 4096, width);
    }
    write_wide(streams, b.mixer_write, w->update, nullptr, n, stream);
}

void feed_forward_parts(const Block& b, Work* w, void* scratch, int n, cudaStream_t stream) {
    const Linear project_rows{n,stream};
    const int hidden = b.router ? 4096 : 12288;
    project_rows(w->x, b.w1, w->hidden, width, hidden);
    clamped_relu2(w->hidden, hidden*n, stream);
    project_rows(w->hidden, b.w2, w->update, hidden, width);
    if (b.router) {
        project_rows(w->skip, b.router, w->scores, width, expert_count);
        route(w->scores, b.bias, w->ids, w->routing, b.counts, &w->input.decode, n, stream);
        project_rows(w->skip, b.down, w->latent, width, 768);
        if (n == 1) experts(b.table, w->ids, w->routing, w->latent, w->mid, w->partial, w->mixture, stream);
        else experts_batch(b.table, w->ids, w->routing, w->latent, w->mid, w->partial, w->mixture, n, scratch, stream);
        kernels::rms_norm_rows(w->mixture, b.latent_norm, n, 768, 1.e-5f, w->normed, stream);
        project_rows(w->normed, b.up, w->routed, 768, width);
    }
}

void feed_forward(const Block& b, Work* w, void* scratch, int n, cudaStream_t stream) {
    auto* streams = &w->streams[0][0];
    read_wide(streams, b.ffn, w->x, n, stream);
    feed_forward_parts(b,w,scratch,n,stream);
    write_wide(streams, b.ffn_write, w->update, b.router ? w->routed : nullptr, n, stream);
}
}  // namespace basalt::models::nemochonk
