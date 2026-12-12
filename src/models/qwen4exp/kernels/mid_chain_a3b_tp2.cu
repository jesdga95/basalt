// src/models/qwen4exp/kernels/mid_chain_a3b_tp2.cu - the GDN layer's middle as one persistent kernel (mid_chain.cu)
// built at the TP=2 2048-wide sharded shape (8 key heads, 16 GDN value heads).
#define MID_VARIANT 2
#define MID_N 2048
#define MID_HK 8
#define MID_HV 16
#define MID_TUNED 0
#define MID_SPLIT -4
#define MID_NS mkmid_a3b_tp2
#include "mid_chain.cu"
