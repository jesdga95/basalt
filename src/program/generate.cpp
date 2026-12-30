// src/program/generate.cpp - the generate driver: it composes the components into a token.
//
//     embed_row(token)  ->  48 captured layer graphs (the CPU expert pool behind the doorbell)  ->
//     lm_head(R)        ->  sample        ->  embed_row(next)  ->  ...
//
// There is no tokenizer here: the prompt arrives as ids via `--tokens`, so a logit comparison against a reference runs
// on the same ids on both sides.

#include "basalt/core/start_refusal.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "generate/run.hpp"
#include "basalt/core/expert_telemetry.hpp"
#include "basalt/protocol.hpp"
#include "basalt/platform/clock.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>

namespace {
class ClusterPublisher {
public:
    explicit ClusterPublisher(bool enabled) {
        if(!enabled) return;
        try {worker_=std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex_);
            while(!stop_) {
                lock.unlock();
                try {
                    const auto snapshot=basalt::core::expert_cluster_metrics();
                    if(!snapshot.empty()) basalt::protocol::emit_text("XCLUSTER "+snapshot+"\n");
                } catch(...) {}
                lock.lock();changed_.wait_for(lock,std::chrono::seconds(1),[this]{return stop_;});
            }
        });} catch(...) {basalt::log::warn("telemetry","cluster publisher unavailable");}
    }
    ~ClusterPublisher() {
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;changed_.notify_all();}
        if(worker_.joinable()) worker_.join();
    }
private:
    std::mutex mutex_;std::condition_variable changed_;bool stop_=false;std::thread worker_;
};
}

int main(int argc, char** argv) {
    basalt::platform::ensure_thread_stack_covers_tls();   // before the first thread starts
    // closed inside a window: the GPU's waits for the host end first, or the card would wait on for a process that is gone
    basalt::platform::on_console_end([] { basalt::core::release_gpu_waits(nullptr); });
    bool serve=false,cluster=false;
    for(int i=1;i<argc;++i) {
        if(std::string(argv[i])=="--serve") serve=true;
        if(std::string(argv[i])=="--expert-cluster") cluster=true;
    }
    ClusterPublisher publisher(serve && cluster);
    return basalt::core::start_exit_code(basalt::program::generate::run(argc, argv));
}
