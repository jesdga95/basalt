#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace basalt::models::nemochonk {

constexpr int width = 3072;
constexpr int prompt_rows = 1024;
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
    uint32_t* counts;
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
// Verify a draft in one forward pass. Prefix r+1 can be committed by
// restoring snapshots[r]; the full window already lives in the active state.
struct Verification {
    Recurrent* snapshots;
    int layer;
};
// Each projection has contiguous token-major rows. The block never changes
// the shape of the recurrent state or the layout of a cached KV row.
struct DeltaWork {
    float q[3072*prompt_rows], k[9216*prompt_rows], v[4608*prompt_rows];
    float gate[1536*prompt_rows], beta[72*prompt_rows], decay[24*prompt_rows], y[1536*prompt_rows];
};
struct AttentionWork {
    float q[4096*prompt_rows], k[256*prompt_rows], v[256*prompt_rows], y[4096*prompt_rows];
    float iq[512*prompt_rows], ik[128*prompt_rows], iw[4*prompt_rows], tmp[3072*prompt_rows];
};
struct Input {
    int pos, decode, tokens[prompt_rows];
};
struct Work {
    Input input;
    int pos[prompt_rows], ids[10*prompt_rows];
    float routing[10*prompt_rows];
    alignas(16) float scores[512*prompt_rows];
    float streams[prompt_rows][3*width], x[width*prompt_rows], update[width*prompt_rows];
    float skip[width*prompt_rows], routed[width*prompt_rows];
    float latent[768*prompt_rows], mixture[768*prompt_rows], normed[768*prompt_rows];
    float mid[10*4096*prompt_rows], partial[10*768*prompt_rows], hidden[12288*prompt_rows];
    union {
        DeltaWork delta;
        AttentionWork mqa;
    };
};
static_assert(offsetof(Work, latent)%16 == 0 && offsetof(Work, mid)%16 == 0 && offsetof(Work, mqa)%16 == 0);
static_assert(offsetof(Input, tokens) == 2*sizeof(int));

void embed(Matrix embedding, Work* w, int n, cudaStream_t stream, const float* image = nullptr);
void read_wide(const float* streams, Read read, float* x, int n, cudaStream_t stream);
void write_wide(float* streams, Write write, const float* y, const float* extra, int n, cudaStream_t stream);
void delta_product(Delta d, DeltaWork* w, DeltaState* state, int n, cudaStream_t stream, Verification save);
void route(const float* logits, Vector bias, int* ids, float* weights, uint32_t* counts,
           const int* decode, int n, cudaStream_t stream);
void clamped_relu2(float* x, int n, cudaStream_t stream);

void mixer(const Block& b, Work* w, DeltaState* state, uint16_t* kv, void* scratch, int capacity,
           int bucket, int n, cudaStream_t stream, Verification save, bool fp8);
void feed_forward_parts(const Block& b, Work* w, void* scratch, int n, cudaStream_t stream);
void feed_forward(const Block& b, Work* w, void* scratch, int n, cudaStream_t stream);
}  // namespace basalt::models::nemochonk
