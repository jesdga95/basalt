#include "session.hpp"
#include "checkpoint.hpp"
#include "placement.hpp"
#include "attention.hpp"
#include "experts.hpp"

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
    void* scratch_;
    float *logits_, *lp_;
    int *pick_, *history_;
    int history_len_ = 0;
    core::HeadDraws draws_;
    kernels::SamplerParams sampling_{};
    std::map<int,core::CapturedGraph> graphs_;
    std::unique_ptr<std::FILE,decltype(&std::fclose)> dump_{nullptr,&std::fclose};
    float* trace_ = nullptr;
    std::vector<float> host_trace_;

    static constexpr int trace_rows = 16;
    static constexpr int trace_width = 72*3*width;
    void body(int bucket, int n) {
        embed(net_.embedding,w_,n,st_);
        int gdp = 0, attention_layer = 0, layer = 0;
        const auto record = [&] {
            if (trace_) check(cudaMemcpy2DAsync(trace_+layer++*3*width,trace_width*sizeof(float),
                w_->streams,sizeof(w_->streams[0]),sizeof(w_->streams[0]),n,cudaMemcpyDeviceToDevice,st_));
        };
        for (const auto& b : net_.blocks) {
            DeltaState* recurrent = b.delta.gate ? &states_->layers[gdp++] : nullptr;
            auto* cache = recurrent ? nullptr : kv_ + size_t(attention_layer++)*context_*640;
            mixer(b,w_,recurrent,cache,scratch_,context_,bucket,n,st_);
            record();
            if (b.w1) {
                feed_forward(b,w_,scratch_,n,st_);
                record();
            }
        }
    }

    // Capture only the repeatable decode shape. Prompt blocks keep their exact
    // length, including the last partial block and conversation boundaries.
    void advance(const int* tokens, int pos, int rows, bool decode) {
        if (pos < 0 || rows < 1 || rows > prompt_rows || pos > context_-rows)
            throw std::runtime_error("row range outside the context");
        for (int i = 0; i < rows; ++i)
            if (tokens[i] < 0 || tokens[i] >= vocab) throw std::runtime_error("invalid token");
        if (pos == 0) {
            check(cudaMemsetAsync(states_,0,sizeof(Recurrent),st_));
            next_ = 0;
        }
        if (pos != next_) throw std::runtime_error("non-contiguous recurrent state");
        has_logits_ = false;
        int n = 2048;
        while (n < pos+rows) n *= 2;
        const int bucket = std::min(n,context_);
        auto& graph = graphs_[bucket];
        std::string err;
        if (rows == 1 && !graph.valid()) {
            if (!graph.begin(st_,err)) throw std::runtime_error(err);
            try {
                body(bucket,1);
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
        std::copy_n(tokens,rows,input_.tokens);
        check(cudaMemcpyAsync(&w_->input,&input_,sizeof(int)*(rows+2),cudaMemcpyHostToDevice,st_));
        if (rows == 1) {
            if (!graph.launch(st_,err)) throw std::runtime_error(err);
        } else {
            body(bucket,rows);
            check(cudaGetLastError());
        }
        if (trace_) {
            const size_t count = size_t(trace_width)*rows;
            check(cudaMemcpyAsync(host_trace_.data(),trace_,count*sizeof(float),cudaMemcpyDeviceToHost,st_));
            check(cudaStreamSynchronize(st_));
            if (std::fwrite(host_trace_.data(),sizeof(float),count,dump_.get()) != count)
                throw std::runtime_error("layer dump write failed");
        }
        next_ += rows;
    }

    core::HeadRows head() const {
        return {logits_,st_,history_len_ ? history_ : nullptr,history_len_,nullptr};
    }
    static Result error(const std::string& msg) { return {Status::Error,"nemochonk: "+msg}; }

public:
    Session(const Network& net, int context, Placement& place, const std::string& dump)
        : CheckpointSession(context), net_(net), place_(place) {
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
        kv_ = buffers_.take<uint16_t>(size_t(context)*kv_layers*640);
        scratch_ = buffers_.take<uint8_t>(std::max(attention_scratch_bytes(context),experts_scratch_bytes(prompt_rows)));
        logits_ = buffers_.take<float>(vocab);
        pick_ = buffers_.take<int>();
        history_ = buffers_.take<int>(context);
        lp_ = buffers_.take<float>(kernels::row_logprobs_scratch_floats(1,vocab)+kernels::kLogprobStride);
        draws_.init(vocab,[this](size_t n) {
            bool ok = true;
            return core::device_take(buffers_.owned,n,ok);
        });
    }

    int prefill_window_rows() const override { return prompt_rows; }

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
        if (r.n_tokens != 1 || !r.tokens || r.pos < 0 || r.pos >= context_)
            return error("expected a single in-context decode row");
        if (r.history_len < 0 || r.history_len > context_)
            return error("invalid penalty history");
        advance(r.tokens,int(r.pos),1,true);
        read_wide(&w_->streams[0][0],net_.readout,w_->x,1,st_);
        kernels::bf16_gemv_fp32_mmvf(w_->x,net_.head,logits_,width,vocab,st_);
        sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
        if (!r.sampling) { sampling_.greedy = true; sampling_.temperature = 0; }
        history_len_ = r.history ? r.history_len : 0;
        if (history_len_)
            check(cudaMemcpyAsync(history_,r.history,history_len_*sizeof(int),cudaMemcpyHostToDevice,st_));
        if (r.logits) check(cudaMemcpyAsync(r.logits,logits_,vocab*sizeof(float),cudaMemcpyDeviceToHost,st_));
        if (r.next_token || r.row_tokens) {
            std::string err;
            int32_t token;
            if (!draws_.redraw(head(),0,sampling_,nullptr,nullptr,true,pick_,&token,err)) return error(err);
            if (r.next_token) *r.next_token = token;
            if (r.row_tokens) *r.row_tokens = token;
        } else check(cudaStreamSynchronize(st_));
        place_.observe(1,false,st_);
        has_logits_ = true;
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result set_logit_bias(const float* bias) override {
        std::string err;
        return draws_.set_bias(bias,st_,err) ? Result{} : error(err);
    }
    bool slot_logit_bias() const override { return true; }
    Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) override {
        if (row || !has_logits_) return error("no saved logit row");
        std::string err;
        return draws_.redraw(head(),0,sampling_,mask,bias,true,pick_,&token,err) ? Result{} : error(err);
    }
    Result copy_logits(int row, float* out) override {
        if (row || !has_logits_ || !out) return error("no saved logit row");
        if (cudaMemcpy(out,logits_,vocab*sizeof(float),cudaMemcpyDeviceToHost) != cudaSuccess)
            return error("logit transfer failed");
        return {};
    }
    Result row_logprobs(int row, int n, const int32_t* picks, int top, float* out) override {
        if (row || n != 1 || !has_logits_) return error("no saved logit row");
        auto* dst = lp_ + kernels::row_logprobs_scratch_floats(1,vocab);
        if (draws_.logprobs(head(),0,1,picks,top,lp_,dst,pick_,out) != core::HeadDraws::Logprobs::ok)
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
    std::vector<CardKv> kv_by_card() const override { return {{0,uint64_t(context_)*kv_layers*640*2}}; }
    double off_card_expert_share() const override { return 1.-double(place_.slots)/Placement::total; }
    std::string info_words() const override {
        return "nemochonk=1 mx_vram="+std::to_string(place_.slots)+" mx_ram="+std::to_string(Placement::total-place_.slots);
    }
};
}  // namespace

std::unique_ptr<model::ModelSession> make_session(const Network& net, int context, Placement& place,
                                                  const std::string& dump) {
    return std::make_unique<Session>(net,context,place,dump);
}
}  // namespace basalt::models::nemochonk
