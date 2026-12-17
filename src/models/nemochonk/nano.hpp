#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace basalt::models::nemochonk {

constexpr int width = 3072;
constexpr int vocab = 262144;
constexpr int max_context = 1 << 20;
constexpr int expert_count = 512;
constexpr int moe_layers = 28;
constexpr int n_blocks = 40;
constexpr int kv_layers = 8;
constexpr char pattern[] = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
static_assert(sizeof(pattern) == 73);

using Matrix = const uint16_t*;
using Vector = const float*;

struct Read {
    Vector logit, norm;
};
struct Write {
    Vector logit, retention;
};
struct Delta {
    Matrix gate, beta, decay;
    Vector conv_q, conv_k, conv_v, a_log, dt_bias, o_norm;
};
struct Indexer {
    Matrix q, k, weights;
    Vector q_norm, q_bias, k_norm, k_bias;
};
struct Block {
    Read mixer;
    Write mixer_write;
    Matrix q, k, v, o;
    Delta delta;
    Indexer index;
    Read ffn;
    Write ffn_write;
    Matrix w1, w2;
    Read shortcut;
    Matrix router, down, up;
    Vector bias, latent_norm;
    const uint8_t* const* table;
};
struct Network {
    Matrix embedding, head;
    Read readout;
    Block blocks[n_blocks];
};

struct DeltaState {
    float q[3][3072], k[3][9216], v[3][4608];
    float s[24][64][128];
};
struct Recurrent {
    DeltaState layers[n_blocks-kv_layers];
};
struct DeltaWork {
    float q[3072], k[9216], v[4608], gate[1536], beta[72], decay[24], y[1536];
};
struct AttentionWork {
    float q[4096], k[256], v[256], y[4096];
    float iq[512], ik[128], iw[4], tmp[3072];
};
struct Work {
    int token, pos;
    int ids[10];
    float routing[10];
    alignas(16) float scores[512];
    float streams[3][width], x[width], update[width], skip[width], routed[width];
    float latent[768], mixture[768], normed[768], mid[10*4096], partial[10*768];
    float hidden[12288];
    DeltaWork delta;
    AttentionWork mqa;
};
static_assert(offsetof(Work, latent)%16 == 0 && offsetof(Work, mid)%16 == 0 && offsetof(Work, mqa)%16 == 0);
static_assert(offsetof(Work, pos) == sizeof(int));

void embed(Matrix embedding, const int* token, float* streams, cudaStream_t stream);
void read_wide(const float* streams, Read read, float* x, cudaStream_t stream);
void write_wide(float* streams, Write write, const float* y, const float* extra, cudaStream_t stream);
void delta_product(Delta d, DeltaWork* w, DeltaState* state, cudaStream_t stream);
void route(const float* logits, Vector bias, int* ids, float* weights, cudaStream_t stream);
void clamped_relu2(float* x, int n, cudaStream_t stream);

// One token per call, with all persistent state owned by the session.
void mixer(const Block& b, Work* w, DeltaState* state, uint16_t* kv, void* scratch, int capacity,
           int bucket, cudaStream_t stream);
void feed_forward(const Block& b, Work* w, cudaStream_t stream);
}  // namespace basalt::models::nemochonk
