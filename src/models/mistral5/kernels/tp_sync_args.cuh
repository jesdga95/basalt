// src/models/mistral5/kernels/tp_sync_args.cuh - the SyncArgs bundle handed to the TP kernels in tp_ops.cu, and the
// sync_args builder that fills it from a TpSync.
//
// Part of tp_ops.cu: it is included there after next_epoch, inside the same anonymous namespace. The tpseg buffers
// stay null unless BASALT_TP_TIMING is set (see tp_latent_ar_norm_helpers.cuh).
struct SyncArgs {
    float* my_recv;
    float* peer_recv;
    int stride;
    int rank;
    uint64_t* my_epoch;
    uint64_t* my_sig;
    uint64_t* peer_sig;
    uint32_t* arrive_cnt;
    uint64_t* local_ready;
    const uint32_t* abort_flag;
    uint32_t* timeout_flag;
    uint64_t* my_words;
    uint64_t* peer_words;
    unsigned long long* tpseg = nullptr;
    unsigned long long* tpseg_n = nullptr;
};

static unsigned long long* g_tpseg_mapped = nullptr;
static unsigned long long* g_tpseg_n_mapped = nullptr;
SyncArgs sync_args(const TpSync& s) {
    SyncArgs sa{s.my_recv_f32, s.peer_recv_f32, s.max_f32_elems, s.rank, s.my_epoch, s.my_sig, s.peer_sig,
                s.arrive_cnt, s.local_ready, s.d_abort, s.d_timeout, s.my_words, s.peer_words};
    static const bool tpseg_on = std::getenv("BASALT_TP_TIMING") != nullptr;
    if (tpseg_on) { sa.tpseg = g_tpseg_mapped; sa.tpseg_n = g_tpseg_n_mapped; }
    return sa;
}
