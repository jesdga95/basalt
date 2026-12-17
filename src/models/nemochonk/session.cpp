#include "session.hpp"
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

class Session final : public model::ModelSession {
    const Network& net_;
    const int context_;
    const int& on_card_;
    Buffers buffers_;
    cudaStream_t st_;
    Work* w_;
    Recurrent* states_;
    uint16_t* kv_;
    void* scratch_;
    float *logits_, *lp_;
    int *pick_, *history_;
    int history_len_ = 0, next_ = 0;
    bool has_logits_ = false;
    core::HeadDraws draws_;
    kernels::SamplerParams sampling_{};
    std::map<int,core::CapturedGraph> graphs_;
    std::unique_ptr<std::FILE,decltype(&std::fclose)> dump_{nullptr,&std::fclose};
    float* trace_ = nullptr;
    std::vector<float> host_trace_;

    void body(int bucket) {
        embed(net_.embedding,&w_->token,&w_->streams[0][0],st_);
        int gdp = 0, attention_layer = 0, layer = 0;
        const auto record = [&] {
            if (trace_) check(cudaMemcpyAsync(trace_ + layer++*3*width, w_->streams, sizeof(w_->streams),
                                               cudaMemcpyDeviceToDevice,st_));
        };
        for (const auto& b : net_.blocks) {
            DeltaState* recurrent = b.delta.gate ? &states_->layers[gdp++] : nullptr;
            auto* cache = recurrent ? nullptr : kv_ + size_t(attention_layer++)*context_*640;
            mixer(b,w_,recurrent,cache,scratch_,context_,bucket,st_);
            record();
            if (b.w1) {
                feed_forward(b,w_,st_);
                record();
            }
        }
    }

    // One graph per indexer capacity, shared between prompt and decode.
    // The input token and its absolute position are device data, never graph constants.
    void advance(int token, int pos) {
        if (token < 0 || token >= vocab || pos < 0 || pos >= context_)
            throw std::runtime_error("token or position outside the model range");
        if (pos == 0) {
            check(cudaMemsetAsync(states_,0,sizeof(Recurrent),st_));
            next_ = 0;
        }
        if (pos != next_) throw std::runtime_error("non-contiguous recurrent state");
        has_logits_ = false;
        int n = 2048;
        while (n <= pos) n *= 2;
        const int bucket = std::min(n,context_);
        auto& graph = graphs_[bucket];
        std::string err;
        if (!graph.valid()) {
            if (!graph.begin(st_,err)) throw std::runtime_error(err);
            try {
                body(bucket);
                check(cudaGetLastError());
            } catch (...) {
                cudaGraph_t abandoned = nullptr;
                cudaStreamEndCapture(st_,&abandoned);
                if (abandoned) cudaGraphDestroy(abandoned);
                throw;
            }
            if (!graph.end(st_,err)) throw std::runtime_error(err);
        }
        const int row[2] = {token,pos};
        check(cudaMemcpyAsync(&w_->token,row,sizeof(row),cudaMemcpyHostToDevice,st_));
        if (!graph.launch(st_,err)) throw std::runtime_error(err);
        if (trace_) {
            check(cudaMemcpyAsync(host_trace_.data(),trace_,host_trace_.size()*sizeof(float),cudaMemcpyDeviceToHost,st_));
            check(cudaStreamSynchronize(st_));
            if (std::fwrite(host_trace_.data(),sizeof(float),host_trace_.size(),dump_.get()) != host_trace_.size())
                throw std::runtime_error("layer dump write failed");
        }
        ++next_;
    }

    core::HeadRows head() const {
        return {logits_,st_,history_len_ ? history_ : nullptr,history_len_,nullptr};
    }
    static Result error(const std::string& msg) { return {Status::Error,"nemochonk: "+msg}; }

public:
    Session(const Network& net, int context, const int& on_card, const std::string& dump)
        : net_(net), context_(context), on_card_(on_card) {
        check(cudaStreamCreateWithFlags(&buffers_.stream,cudaStreamNonBlocking));
        st_ = buffers_.stream;
        w_ = buffers_.take<Work>();
        if (!dump.empty()) {
            dump_.reset(platform::open_file_utf8(dump+"/nemochonk.f32","wb"));
            if (!dump_) throw std::runtime_error("cannot open layer dump in "+dump);
            host_trace_.resize(72*3*width);
            trace_ = buffers_.take<float>(host_trace_.size());
        }
        states_ = buffers_.take<Recurrent>();
        kv_ = buffers_.take<uint16_t>(size_t(context)*kv_layers*640);
        scratch_ = buffers_.take<uint8_t>(attention_scratch_bytes(context));
        logits_ = buffers_.take<float>(vocab);
        pick_ = buffers_.take<int>();
        history_ = buffers_.take<int>(context);
        lp_ = buffers_.take<float>(kernels::row_logprobs_scratch_floats(1,vocab)+kernels::kLogprobStride);
        draws_.init(vocab,[this](size_t n) {
            bool ok = true;
            return core::device_take(buffers_.owned,n,ok);
        });
    }

    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if (r.n_images || !r.tokens || r.pos < 0 || r.n_tokens < 0 || r.pos > context_-r.n_tokens)
            return error("invalid text prompt or context exceeded");
        for (int i = 0; i < r.n_tokens; ++i) {
            if (r.stop && r.stop()) return {Status::Refused,"nemochonk: prompt cancelled"};
            advance(r.tokens[i],int(r.pos)+i);
            check(cudaStreamSynchronize(st_));
            if (r.progress) r.progress(i+1);
        }
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result decode_window(const model::DecodeRequest& r) override try {
        if (r.n_tokens != 1 || !r.tokens || r.pos < 0 || r.pos >= context_)
            return error("expected a single in-context decode row");
        if (r.history_len < 0 || r.history_len > context_)
            return error("invalid penalty history");
        advance(r.tokens[0],int(r.pos));
        read_wide(&w_->streams[0][0],net_.readout,w_->x,st_);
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
    std::vector<CardExperts> experts_by_card() const override {
        return {{0,moe_layers*on_card_,uint64_t(moe_layers)*on_card_*kExpertBytes}};
    }
    std::vector<CardKv> kv_by_card() const override { return {{0,uint64_t(context_)*kv_layers*640*2}}; }
    double off_card_expert_share() const override { return 1.-double(on_card_)/expert_count; }
    std::string info_words() const override {
        return "nemochonk=1 mx_vram="+std::to_string(on_card_)+" mx_ram="+std::to_string(expert_count-on_card_);
    }
};
}  // namespace

std::unique_ptr<model::ModelSession> make_session(const Network& net, int context, const int& on_card,
                                                  const std::string& dump) {
    return std::make_unique<Session>(net,context,on_card,dump);
}
}  // namespace basalt::models::nemochonk
