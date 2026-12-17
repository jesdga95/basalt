#include "session.hpp"
#include "checkpoint.hpp"
#include "placement.hpp"
#include "attention.hpp"
#include "experts.hpp"
#include "mtp.hpp"
#include "vision.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <stdexcept>

namespace basalt::models::nemochonk {
namespace {
using model::Result;
using model::Status;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Closes the layer-dump file when the session ends. A functor, not decltype(&fclose), so the
// FILE* attribute stays out of a template argument.
struct FileCloser {
    void operator()(std::FILE* f) const { if (f) std::fclose(f); }
};

struct Buffers {
    cudaStream_t stream = nullptr;
    std::vector<void*> owned;
    ~Buffers() {
        if (stream) cudaStreamSynchronize(stream);
        for (void* p : owned) cudaFree(p);
        if (stream) cudaStreamDestroy(stream);
    }
    template<class T>
    T* take(size_t n = 1) {
        bool ok = true;
        auto* p = static_cast<T*>(core::device_take(owned,n*sizeof(T),ok));
        if (!ok) throw std::runtime_error("out of device memory for session buffers");
        return p;
    }
};

class Session final : public CheckpointSession {
    const Network& net_;
    Placement& place_;
    Input input_{};
    Buffers buffers_;
    Work* w_;
    const Vision* vision_;
    const Mtp* mtp_;
    const int window_;
    Recurrent* snapshots_ = nullptr;
    float* image_ = nullptr;
    int* positions_ = nullptr;
    int* proposals_ = nullptr;
    float *confidence_ = nullptr, *draft_h_ = nullptr, *draft_logits_ = nullptr;
    int anchor_ = 0, offered_ = 0, last_rows_ = 0, last_start_ = 0, logit_rows_ = 0;
    void* scratch_;
    float *logits_, *lp_;
    int *pick_, *history_;
    int history_len_ = 0;
    core::HeadDraws draws_;
    kernels::SamplerParams sampling_{};
    std::map<std::pair<int,int>,core::CapturedGraph> graphs_;
    std::unique_ptr<std::FILE,FileCloser> dump_;
    float* trace_ = nullptr;
    std::vector<float> host_trace_;

    static constexpr int trace_rows = 16;
    static constexpr int trace_width = 72*3*width;
    void body(int bucket, int n, bool verify, const float* image) {
        embed(net_.embedding,w_,n,st_,image);
        int gdp = 0, attention_layer = 0, layer = 0;
        const auto record = [&] {
            if (trace_) check(cudaMemcpy2DAsync(trace_+layer++*3*width,trace_width*sizeof(float),
                w_->streams,sizeof(w_->streams[0]),sizeof(w_->streams[0]),n,cudaMemcpyDeviceToDevice,st_));
        };
        for (const auto& b : net_.blocks) {
            const Verification save{verify ? snapshots_ : nullptr,gdp};
            DeltaState* recurrent = b.delta.gate ? &states_->layers[gdp++] : nullptr;
            auto* cache = recurrent ? nullptr : kv_ + size_t(attention_layer++)*context_*cache_words(0);
            mixer(b,w_,recurrent,cache,scratch_,context_,bucket,n,st_,save,fp8_);
            record();
            if (b.w1) {
                feed_forward(b,w_,scratch_,n,st_);
                record();
            }
        }
    }

    uint16_t* draft_kv() const { return kv_+size_t(kv_layers)*context_*cache_words(0); }

    // The CLI commits by supplying the next position. The server calls
    // decode_kept explicitly. Both select the same state snapshot.
    void commit_prefix(int pos) {
        if (pos == next_) return;
        const int keep = pos-last_start_;
        if (!has_logits_ || !snapshots_ || keep <= 0 || keep >= last_rows_ || pos > next_)
            throw std::runtime_error("invalid verification prefix");
        check(cudaMemcpyAsync(states_,snapshots_+keep-1,sizeof(Recurrent),cudaMemcpyDeviceToDevice,st_));
        if (mtp_) check(cudaMemcpyAsync(mtp_hidden_,mtp_hidden_+keep*width,width*sizeof(float),
                                        cudaMemcpyDeviceToDevice,st_));
        next_ = pos;
        last_rows_ = keep;
    }

    void advance(const int* tokens, int pos, int rows, bool decode, const float* image = nullptr) {
        if (pos < 0 || rows < 1 || rows > prompt_rows || pos > context_-rows)
            throw std::runtime_error("row range outside the context");
        if (image) {
            if (!image_) throw std::runtime_error("images require --vision dynamic");
            check(cudaMemcpyAsync(image_,image,size_t(rows)*width*sizeof(float),cudaMemcpyHostToDevice,st_));
        } else {
            for (int i = 0; i < rows; ++i)
                if (tokens[i] < 0 || tokens[i] >= vocab) throw std::runtime_error("invalid token");
        }
        if (pos == 0) {
            check(cudaMemsetAsync(states_,0,sizeof(Recurrent),st_));
            next_ = 0;
        }
        commit_prefix(pos);
        has_logits_ = false;
        int n = 2048;
        while (n < pos+rows) n *= 2;
        const int bucket = std::min(n,context_);
        const bool capture = !image && (rows == 1 || decode);
        auto& graph = graphs_[{bucket,rows}];
        std::string err;
        if (capture && !graph.valid()) {
            if (!graph.begin(st_,err)) throw std::runtime_error(err);
            try {
                body(bucket,rows,rows > 1,nullptr);
                check(cudaGetLastError());
            } catch (...) {
                cudaGraph_t abandoned = nullptr;
                cudaStreamEndCapture(st_,&abandoned);
                if (abandoned) cudaGraphDestroy(abandoned);
                throw;
            }
            if (!graph.end(st_,err)) throw std::runtime_error(err);
        }
        input_.pos = pos;
        input_.decode = decode;
        if (image) std::fill_n(input_.tokens,rows,10);
        else std::copy_n(tokens,rows,input_.tokens);
        check(cudaMemcpyAsync(&w_->input,&input_,sizeof(int)*(rows+2),cudaMemcpyHostToDevice,st_));
        if (capture) {
            if (!graph.launch(st_,err)) throw std::runtime_error(err);
        } else {
            body(bucket,rows,decode && rows > 1,image ? image_ : nullptr);
            check(cudaGetLastError());
        }
        // Pair t is (target hidden[t], input[t+1]). Slot zero carries the
        // preceding target across blocks, including text/image boundaries.
        if (mtp_) {
            read_wide(w_->streams[0],net_.readout,mtp_hidden_+width,rows,st_);
            const int skip = pos == 0 ? 1 : 0;
            if (rows > skip) {
                mtp_cache(*mtp_,net_.embedding,w_->input.tokens+skip,mtp_hidden_+skip*width,
                          positions_+(pos+skip-1),draft_kv(),w_,rows-skip,st_,image ? image_+skip*width : nullptr);
            }
            check(cudaMemcpyAsync(mtp_hidden_,mtp_hidden_+rows*width,width*sizeof(float),cudaMemcpyDeviceToDevice,st_));
        }
        if (trace_) {
            const size_t count = size_t(trace_width)*rows;
            check(cudaMemcpyAsync(host_trace_.data(),trace_,count*sizeof(float),cudaMemcpyDeviceToHost,st_));
            check(cudaStreamSynchronize(st_));
            if (std::fwrite(host_trace_.data(),sizeof(float),count,dump_.get()) != count)
                throw std::runtime_error("layer dump write failed");
        }
        last_start_ = pos;
        last_rows_ = rows;
        next_ += rows;
    }

    core::HeadRows head() const {
        return {logits_,st_,history_len_ ? history_ : nullptr,history_len_,nullptr};
    }
    static Result error(const std::string& msg) { return {Status::Error,"nemochonk: "+msg}; }

public:
    Session(const Network& net, int context, Placement& place, const std::string& dump,
            const Vision* vision, const Mtp* mtp, int window, bool fp8)
        : CheckpointSession(context,fp8), net_(net), place_(place), vision_(vision), mtp_(mtp), window_(window) {
        check(cudaStreamCreateWithFlags(&buffers_.stream,cudaStreamNonBlocking));
        st_ = buffers_.stream;
        w_ = buffers_.take<Work>();
        if (!dump.empty()) {
            dump_.reset(platform::open_file_utf8(dump+"/nemochonk.f32","wb"));
            if (!dump_) throw std::runtime_error("cannot open layer dump in "+dump);
            host_trace_.resize(trace_rows*trace_width);
            trace_ = buffers_.take<float>(host_trace_.size());
        }
        states_ = buffers_.take<Recurrent>();
        if (window_ > 1) snapshots_ = buffers_.take<Recurrent>(window_-1);
        if (vision_) image_ = buffers_.take<float>(prompt_rows*width);
        if (mtp_) {
            mtp_hidden_ = buffers_.take<float>(size_t(prompt_rows+1)*width);
            draft_h_ = buffers_.take<float>(width);
            draft_logits_ = buffers_.take<float>(vocab);
            proposals_ = buffers_.take<int>(window_);
            confidence_ = buffers_.take<float>(window_);
            positions_ = buffers_.take<int>(context);
            std::vector<int> positions(context);
            for (int i = 0; i < context; ++i) positions[i] = i;
            check(cudaMemcpy(positions_,positions.data(),context*sizeof(int),cudaMemcpyHostToDevice));
            check(cudaMemset(mtp_hidden_,0,width*sizeof(float)));
        }
        kv_ = buffers_.take<uint16_t>(cells_bytes(context)/sizeof(uint16_t));
        scratch_ = buffers_.take<uint8_t>(std::max(attention_scratch_bytes(context),experts_scratch_bytes(prompt_rows)));
        logits_ = buffers_.take<float>(window_*vocab);
        pick_ = buffers_.take<int>(window_);
        history_ = buffers_.take<int>(size_t(context)*window_);
        lp_ = buffers_.take<float>(kernels::row_logprobs_scratch_floats(window_,vocab)+window_*kernels::kLogprobStride);
        draws_.init(vocab,[this](size_t n) {
            bool ok = true;
            return core::device_take(buffers_.owned,n,ok);
        });
    }

    int prefill_window_rows() const override { return prompt_rows; }
    // Admission may interleave prompt blocks with other slots' windows,
    // but no other stream may read the expert table during an exchange.
    int prefill_beside_rows() const override { return prompt_rows+1; }

    int max_window() const override { return window_; }
    bool copy_drafts() const override { return window_ > 1; }
    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& count,
                        model::ImageGrid& grid) override {
        if (!vision_) return error("use --vision dynamic with a vision pack");
        return vision_->encode(data,bytes,net_.embedding,rows,count,grid);
    }
    Result prefill_embeddings(const float* rows, int n, int64_t pos, model::ImageGrid) override try {
        if (!rows || n < 1 || pos < 0 || pos > context_-n) return error("invalid vision span");
        for (int done = 0; done < n;) {
            const int count = std::min(n-done,trace_ ? trace_rows : prompt_rows);
            advance(nullptr,int(pos)+done,count,false,rows+size_t(done)*width);
            check(cudaStreamSynchronize(st_));
            done += count;
            place_.observe(count,done == n,st_);
        }
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if (r.n_images || !r.tokens || r.pos < 0 || r.n_tokens < 0 || r.pos > context_-r.n_tokens)
            return error("invalid text prompt or context exceeded");
        for (int i = 0; i < r.n_tokens;) {
            if (r.stop && r.stop()) return {};
            const int rows = std::min(r.n_tokens-i,trace_ ? trace_rows : prompt_rows);
            advance(r.tokens+i,int(r.pos)+i,rows,false);
            check(cudaStreamSynchronize(st_));
            i += rows;
            place_.observe(rows,i == r.n_tokens && !r.more,st_);
            if (r.progress) r.progress(i);
        }
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result decode_window(const model::DecodeRequest& r) override try {
        const int rows = r.n_tokens;
        if (rows < 1 || rows > window_ || !r.tokens || r.pos < 0 || r.pos > context_-rows)
            return error("invalid verification window");
        if (r.history_len < 0 || r.history_len > context_)
            return error("invalid penalty history");
        advance(r.tokens,int(r.pos),rows,true);
        const int count = logit_rows_ = r.row_tokens ? rows : 1;
        const int first = rows-count;
        if (!mtp_) read_wide(w_->streams[first],net_.readout,w_->x,count,st_);
        const auto* x = mtp_ ? mtp_hidden_+(first+1)*width : w_->x;
        kernels::bf16_gemv_fp32_mmvf_multi(x,width,net_.head,logits_,vocab,width,vocab,count,st_);
        sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
        if (!r.sampling) { sampling_.greedy = true; sampling_.temperature = 0; }
        sampling_.logit_bias = draws_.bias();
        history_len_ = r.history ? r.history_len : 0;
        if (history_len_)
            check(cudaMemcpyAsync(history_,r.history,size_t(count)*history_len_*sizeof(int),cudaMemcpyHostToDevice,st_));
        if (r.logits) check(cudaMemcpyAsync(r.logits,logits_+(count-1)*vocab,vocab*sizeof(float),cudaMemcpyDeviceToHost,st_));
        if (r.next_token || r.row_tokens) {
            if (!sampling_.greedy && sampling_.temperature > 0 &&
                kernels::sampler_list_len(sampling_.top_k,vocab) > kernels::kSamplerNarrowMax &&
                !kernels::sampler_wide_reserve(vocab,st_)) return error("cannot reserve sampler workspace");
            kernels::sample_tokens(logits_,count,vocab,history_len_ ? history_ : nullptr,history_len_,sampling_,pick_,st_);
            if (r.row_tokens) check(cudaMemcpyAsync(r.row_tokens,pick_,count*sizeof(int),cudaMemcpyDeviceToHost,st_));
            if (r.next_token) check(cudaMemcpyAsync(r.next_token,pick_+count-1,sizeof(int),cudaMemcpyDeviceToHost,st_));
        }
        check(cudaStreamSynchronize(st_));
        place_.observe(rows,false,st_);
        has_logits_ = true;
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override try {
        for (int i = 0; i < n; ++i) {
            auto* s = static_cast<Session*>(sessions[i]);
            if (kept[i] < 1 || kept[i] > s->last_rows_) return error("invalid accepted row count");
            s->commit_prefix(s->last_start_+kept[i]);
        }
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override try {
        offered_ = 0;
        if (!mtp_) return {Status::NotImplemented,"MTP is disabled"};
        if (pos < 1 || pos > context_ || anchor < 0 || anchor >= vocab) return error("invalid MTP anchor");
        commit_prefix(int(pos));
        offered_ = std::max(0,std::min({n,window_-1,context_-int(pos)-1}));
        if (!offered_) return {};
        anchor_ = anchor;
        check(cudaMemcpyAsync(proposals_,&anchor_,sizeof(int),cudaMemcpyHostToDevice,st_));
        propose(0);
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    void propose(int i) {
        const int pair = next_-1+i;
        int bucket = 2048;
        while (bucket <= pair) bucket *= 2;
        mtp_step(*mtp_,net_.embedding,proposals_+i,i ? draft_h_ : mtp_hidden_,positions_+pair,
                 draft_kv(),w_,draft_h_,scratch_,context_,std::min(context_,bucket),st_);
        kernels::bf16_gemv_fp32_mmvf(draft_h_,net_.head,draft_logits_,width,vocab,st_);
        if (!kernels::sample_greedy_top_prob(draft_logits_,1,vocab,nullptr,proposals_+i+1,confidence_+i,st_))
            throw std::runtime_error("MTP greedy proposal failed");
    }

    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override try {
        const int wanted = std::min(max_n,offered_);
        offered_ = 0;
        n = 0;
        if (wanted <= 0) return {};
        float chances[3]{};
        while (n < wanted) {
            if (n > 0) {
                // Ask the shared policy if even a perfect next proposal
                // could extend this prefix before computing another step.
                chances[n] = 1.f;
                if (need && !need(chances,n,wanted)) break;
                propose(n);
            }
            check(cudaMemcpyAsync(ids+n,proposals_+n+1,sizeof(int),cudaMemcpyDeviceToHost,st_));
            check(cudaMemcpyAsync(chances+n,confidence_+n,sizeof(float),cudaMemcpyDeviceToHost,st_));
            check(cudaStreamSynchronize(st_));
            if (conf) conf[n] = chances[n];
            ++n;
        }
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result set_logit_bias(const float* bias) override {
        std::string err;
        return draws_.set_bias(bias,st_,err) ? Result{} : error(err);
    }
    bool slot_logit_bias() const override { return true; }
    Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) override {
        if (row < 0 || row >= logit_rows_ || !has_logits_) return error("no saved logit row");
        std::string err;
        return draws_.redraw(head(),row,sampling_,mask,bias,true,pick_,&token,err) ? Result{} : error(err);
    }
    Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= logit_rows_ || !has_logits_ || !out) return error("no saved logit row");
        if (cudaMemcpy(out,logits_+row*vocab,vocab*sizeof(float),cudaMemcpyDeviceToHost) != cudaSuccess)
            return error("logit transfer failed");
        return {};
    }
    Result row_logprobs(int row, int n, const int32_t* picks, int top, float* out) override {
        if (row < 0 || n < 1 || n > logit_rows_-row || !has_logits_) return error("no saved logit row");
        auto* dst = lp_ + kernels::row_logprobs_scratch_floats(window_,vocab);
        if (draws_.logprobs(head(),row,n,picks,top,lp_,dst,pick_,out) != core::HeadDraws::Logprobs::ok)
            return error("log probabilities failed");
        return {};
    }
    std::pair<int,int> routed_experts() const override { return {expert_count,kExpertTopK}; }
    void between_requests() override { place_.observe(0,true,st_); }
    ExpertCounts expert_counts() const override {
        place_.refresh(st_);
        return place_.stats;
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        place_.refresh(st_);
        place_.map(total,homes,routed);
        return true;
    }
    std::vector<CardExperts> experts_by_card() const override {
        return {{0,place_.slots,uint64_t(place_.slots)*kExpertBytes}};
    }
    std::vector<CardKv> kv_by_card() const override { return {{0,cells_bytes(context_)}}; }
    double off_card_expert_share() const override { return 1.-double(place_.slots)/Placement::total; }
    std::string info_words() const override {
        return "nemochonk=1 mx_vram="+std::to_string(place_.slots)+" mx_ram="+std::to_string(Placement::total-place_.slots);
    }
};
}  // namespace

std::unique_ptr<model::ModelSession> make_session(const Network& net, int context, Placement& place,
                                                  const std::string& dump, Vision* vision, const Mtp* mtp, int window,
                                                  bool fp8) {
    return std::make_unique<Session>(net,context,place,dump,vision,mtp,window,fp8);
}
}  // namespace basalt::models::nemochonk
