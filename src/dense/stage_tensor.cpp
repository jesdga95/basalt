// src/dense/stage_tensor.cpp - two-card tensor parallelism for the dense stack: rank-1 peer attachment and lockstep prompt chunks.
#include "internal.hpp"
#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace basalt::dense {

struct TpPeer {
    int dev = -1;
    ModelPtr model;
    kernels::TpSync sync0, sync1;

    // Persistent rank-1 worker thread for lockstep prompt chunk execution
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    bool stop = false;
    bool has_work = false;
    bool work_ok = true;
    std::string work_err;
    SessionState* work_st = nullptr;
    const int32_t* work_tokens = nullptr;
    const float* work_rows = nullptr;
    int work_T = 0;
    int64_t work_pos = 0;
    const int32_t* work_pos3 = nullptr;
    bool work_read_last = false;
    std::thread worker;

    ~TpPeer() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_one();
            worker.join();
        }
        model.reset();
        kernels::tp_sync_free(sync0, sync1);
    }

    void start_worker() {
        worker = std::thread([this]() {
            cudaSetDevice(dev);
            for (;;) {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || has_work; });
                if (stop) break;
                SessionState* st = work_st;
                const int32_t* tok = work_tokens;
                const float* rows = work_rows;
                const int T = work_T;
                const int64_t pos = work_pos;
                const int32_t* pos3 = work_pos3;
                const bool rl = work_read_last;
                lk.unlock();

                std::string err;
                bool ok = model->ensure_chunk(err);
                if (ok) {
                    chunk_start(*model, *st, tok, rows, T, pos3);
                    chunk_layers(*model, *st, T, pos, 0, model->g.n_layers, nullptr, rl);
                    if (cudaStreamSynchronize(st->stream) != cudaSuccess) {
                        err = std::string("tp rank1 chunk sync: ") + cudaGetErrorString(cudaGetLastError());
                        ok = false;
                    }
                }
                {
                    std::lock_guard<std::mutex> dlk(mu);
                    work_ok = ok;
                    work_err = std::move(err);
                    has_work = false;
                }
                cv_done.notify_one();
            }
        });
    }
};

void TpPeerDeleter::operator()(TpPeer* p) const { delete p; }

bool attach_tensor(Model& m, int dev, const Weights& w, std::string& err) {
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    kernels::wgemm::plan_device(m.home);

    TpPeerPtr p(new TpPeer());
    p->dev = dev;

    const int max_dec_elems = m.rows * m.g.n_embd;
    const int max_chunk_elems = 2048 * m.g.n_embd;
    if (!kernels::tp_sync_init(main_dev, dev, max_dec_elems, max_chunk_elems, p->sync0, p->sync1, err))
        return false;

    {
        const core::OnDevice on(dev);
        Options o = m.o;
        o.layer_begin = 0;
        o.layer_end = m.g.n_layers;
        o.draft = false;
        o.drafter = Drafter::None;
        o.kv_pool = false;
        o.vision = false;
        o.mmproj = {};
        Weights lw = w;
        lw.head = m.w.head;
        lw.mtp = {};
        lw.dflash = {};
        p->model = make_model(m.g, lw, o, err);
        if (!p->model) return false;
        p->model->home = m.home;
        p->model->tp = &p->sync1;
        if (!p->model->ensure_chunk(err)) return false;
    }

    m.tp = &p->sync0;
    m.split_model = p->model.get();
    m.split_dev = dev;
    p->start_worker();
    m.tp_peer = std::move(p);
    return true;
}

bool tp_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos,
              const int32_t* pos3, std::string& err) {
    if (!m.ensure_chunk(err)) return false;
    TpPeer& tp = *m.tp_peer;
    const BlockDrafter* taps = m.o.drafter == Drafter::Block ? &m.w.dflash : nullptr;
    const bool read_last = (st.mtp_kc != nullptr) ||
                           (taps && std::find(taps->target_layers.begin(), taps->target_layers.end(),
                                              m.g.n_layers - 1) != taps->target_layers.end());

    {
        std::lock_guard<std::mutex> lk(tp.mu);
        tp.work_st = st.peer.get();
        tp.work_tokens = tokens;
        tp.work_rows = rows;
        tp.work_T = T;
        tp.work_pos = pos;
        tp.work_pos3 = pos3;
        tp.work_read_last = read_last;
        tp.work_ok = true;
        tp.work_err.clear();
        tp.has_work = true;
    }
    tp.cv_work.notify_one();

    chunk_start(m, st, tokens, rows, T, pos3);
    chunk_layers(m, st, T, pos, 0, m.g.n_layers, taps, read_last);

    bool r1_ok = true;
    std::string r1_err;
    {
        std::unique_lock<std::mutex> lk(tp.mu);
        tp.cv_done.wait(lk, [&]() { return !tp.has_work; });
        r1_ok = tp.work_ok;
        r1_err = tp.work_err;
    }
    if (!r1_ok) {
        err = r1_err;
        return false;
    }
    return chunk_finish(m, st, T, pos, err, pos3);
}

}  // namespace basalt::dense
