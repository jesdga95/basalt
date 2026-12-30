// src/models/mistral5/prompt_iq.cpp - a prompt chunk's routed experts in the formats the tensor cores do not read: the
// decode windows' products over the staged layer, the chunk's pairs grouped by expert so each one's weights are read once.
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prompt experts: ") + cudaGetErrorString(e));
}

}  // namespace

void PromptPath::native_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const bk::NativeExpertLayout& L = m_.pack().experts[(size_t) l].layout;
    Work& w = *w_;
    // all the latents first: `out` can lie over them
    const size_t stride = bk::native_q8_1_bytes(g.n_latent);
    for (int r = 0; r < rows; r += 256)
        bk::native_quantize_q8_1(lat + (size_t) r * g.n_latent, (uint8_t*) w.exq + (size_t) r * stride, g.n_latent,
                                 std::min(256, rows - r), st);
    std::vector<int32_t> choices((size_t) rows * g.n_used);
    check(cudaMemcpyAsync(choices.data(), ids, choices.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    // A split expert is read again in each group. With file read-ahead, pack more
    // routes into the same staging slots, bounded by the unused hidden-row scratch.
    core::FileReads* reader = chosen_pin_ ? m_.tier()->prompt_reader() : nullptr;
    int most = reader ? iq::kFileEntries : iq::kEntries;
    while (bk::native_expert_scratch_bytes(L, most) > ExpertBufs::hidden_bytes(g, rows_)) most /= 2;
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const core::ExpertTier* tier = m_.tier();
    const void* const* dev = &up_h_[(size_t) l * g.n_expert];   // null: to be copied in (with selective_ only)
    iq::Plan& plan = native_plan_;   // (the stream has just run dry: no copy still reads the plan before)
    plan = iq::group_routes(choices, g.n_expert, g.n_used, selective_ ? stage_n_ : 0,
                            [&](int e) { return dev[e] ? iq::Card : tier->ram_blob(l, e) ? iq::Ram : iq::File; }, most);
    check(cudaMemcpyAsync(w.ex_dst, plan.dst.data(), plan.dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(w.ex_tok, plan.tok.data(), plan.tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    if (selective_) chosen_n_ += plan.used;

    const uint64_t slot = m_.stage_slot();
    struct Drain {   // nothing thrown below leaves a read going into a buffer the next prompt frees
        core::FileReads* reader;
        ~Drain() {
            std::string ignored;
            if (reader && reader->busy()) reader->wait(ignored);
        }
    } drain{reader};
    const auto read_ahead = [&](size_t i) {   // group i's experts from the file, once its half's last copies have left the buffer
        if (!reader || i >= plan.groups.size()) return;
        const iq::Group& h = plan.groups[i];
        const size_t b = i % (size_t) banks_;
        check(cudaEventSynchronize(copied_[b]));
        std::vector<core::FileReads::Blob> blobs;
        for (int j = 0; j < h.n; ++j)
            blobs.push_back({m_.pack().experts_range.offset + layer.offset + (uint64_t) h.id[j] * layer.blob_bytes, layer.blob_bytes,
                             chosen_pin_ + (b * stage_n_ + j) * slot});
        reader->start(blobs, /*bulk=*/true);
    };
    size_t first_file = 0;
    while (first_file < plan.groups.size() && plan.groups[first_file].home != iq::File) ++first_file;
    read_ahead(first_file);
    for (size_t i = 0; i < plan.groups.size(); ++i) {
        iq::Group& h = plan.groups[i];
        const size_t b = i % (size_t) banks_;
        if (h.home == iq::Card) {
            for (int j = 0; j < h.n; ++j) h.ptr[j] = (unsigned long long) dev[h.id[j]];
        } else {
            const bool filed = h.home == iq::File && reader;
            std::string err;
            if (filed && !reader->wait(err)) throw std::runtime_error(err);
            chosen_copied_ += h.n, chosen_file_ += h.home == iq::File ? h.n : 0;
            check(cudaStreamWaitEvent(copy_, done_[b], 0));
            for (int j = 0; j < h.n; ++j) {
                const size_t at = (b * stage_n_ + j) * slot;
                h.ptr[j] = (unsigned long long) (staging_ + at);
                const uint8_t* from = filed ? chosen_pin_ + at : tier->host_blob(l, h.id[j]);
                if (!from) throw std::runtime_error("prompt experts: an expert has no copy to read");
                if (filed || tier->pinned_blob(l, h.id[j]))
                    batch_dst_.push_back(staging_ + at), batch_src_.push_back(from), batch_len_.push_back(layer.blob_bytes);
                else
                    check(cudaMemcpyAsync(staging_ + at, from, layer.blob_bytes, cudaMemcpyHostToDevice, copy_));
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
            check(cudaEventRecord(copied_[b], copy_));
            check(cudaStreamWaitEvent(st, copied_[b], 0));
            if (h.home == iq::File) read_ahead(i + 1);
        }
        check(cudaMemcpyAsync(w.ex_ptr, h.ptr, h.n * sizeof(h.ptr[0]), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(w.ex_start, h.start, (h.n + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(w.ex_ng, &h.n, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst + h.first, w.ex_tok + h.first, h.n, h.start[h.n],
                                  w.exq, eb_.xq_h, out, st);
        if (h.home != iq::Card) check(cudaEventRecord(done_[b], st));
    }
}

}  // namespace basalt::models::mistral5
