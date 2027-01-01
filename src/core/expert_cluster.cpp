#include "basalt/core/expert_cluster.hpp"
#include "basalt/core/expert_client.hpp"
#include <algorithm>
#include <condition_variable>
#include <cmath>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <sstream>

namespace basalt::core {
struct ExpertCluster::State {
    struct Peer {
        platform::TcpStream stream;
        ExpertClient client{stream};
        ExpertWorkerBinding binding;
        ExpertLoadReport load;
        std::thread driver;
        ExpertComputeRequest request;
        ExpertComputeResult result;
        bool loaded=false,pending=false,done=true;
        bool sampled=false,busy=false;
        ExpertTelemetry sample;
        std::chrono::steady_clock::time_point sampled_at;
        uint64_t batches=0,cpu_rows=0,gpu_rows=0,rpc_us=0,tx=0,rx=0;
        uint64_t round_trip_us=0,prepare_us=0,submit_us=0,drain_us=0,cancellations=0,failures=0;
    };
    std::vector<std::unique_ptr<Peer>> peers;
    std::map<ExpertKey,size_t> owners;
    uint32_t width=0,picks=0;
    mutable std::mutex mutex;
    std::condition_variable changed;
    bool failed=false,stopping=false,in_flight=false;
    std::string error;
    ExpertClusterStats stats;
    uint32_t coordinator_host=0;
    const std::string epoch=std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());

    void publish() const {
        std::ostringstream out;const auto now=std::chrono::steady_clock::now();
        out<<"{\"schema\":1,\"epoch\":\""<<epoch<<"\",\"coordinator_host\":"<<coordinator_host<<",\"nodes\":[";
        for(size_t i=0;i<peers.size();++i) {
            const auto& p=*peers[i];
            const auto age=p.sampled?std::chrono::duration_cast<std::chrono::milliseconds>(now-p.sampled_at).count()+p.sample.age_ms:0;
            out<<(i?",":"")<<"{\"host\":"<<p.binding.identity.host<<",\"state\":\""
               <<(failed?"failed":stopping?"stopped":!p.loaded?"loading":p.busy?"busy":"ready")
               <<"\",\"age_ms\":"<<age<<",\"hardware\":"<<(p.sampled?expert_telemetry_json(p.sample):"null")
               <<",\"cpu_rows\":"<<p.cpu_rows<<",\"gpu_rows\":"<<p.gpu_rows<<",\"batches\":"<<p.batches
               <<",\"rpc_us\":"<<p.rpc_us<<",\"tx_bytes\":"<<p.tx<<",\"rx_bytes\":"<<p.rx
               <<",\"round_trip_us\":"<<p.round_trip_us<<",\"prepare_us\":"<<p.prepare_us
               <<",\"submit_us\":"<<p.submit_us<<",\"drain_us\":"<<p.drain_us
               <<",\"failures\":"<<p.failures<<",\"cancellations\":"<<p.cancellations
               <<",\"queued\":"<<(p.pending?1:0)<<",\"in_flight\":"<<(p.busy?"true":"false")
               <<",\"ready\":"<<(p.loaded && !failed && !stopping?"true":"false")<<",\"pools\":[";
            for(size_t j=0;j<p.load.pools.size();++j) {
                const auto& pool=p.load.pools[j];
                out<<(j?",":"")<<"{\"gpu\":"<<pool.gpu<<",\"experts\":"<<pool.experts<<",\"bytes\":"<<pool.bytes
                   <<",\"reserved\":"<<pool.reserved<<"}";
            }
            out<<"]}";
        }
        out<<"]}";cache_expert_cluster_metrics(out.str());
    }

    void fault(const std::string& detail) {
        // Called with the state lock; connected handles never move or close until every driver joins.
        if(!failed) {
            failed=true;error=detail;
            for(auto& p:peers) if(p->busy || p->pending || !p->loaded) ++p->cancellations;
        }
        for(auto& peer:peers) peer->stream.shutdown();
        publish();
        changed.notify_all();
    }
    void run(Peer& peer) noexcept {
        std::string err;
        try {
            peer.client.telemetry=[&](const ExpertTelemetry& sample) {
                std::lock_guard<std::mutex> lock(mutex);
                peer.sample=sample;peer.sampled=true;peer.sampled_at=std::chrono::steady_clock::now();
                peer.tx=peer.client.tx_bytes();peer.rx=peer.client.rx_bytes();publish();
            };
            ExpertLoadReport load;
            bool ok=peer.client.hello(peer.binding.identity,err) && peer.client.load(load,err);
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(!ok) {if(!failed) ++peer.failures;fault("expert cluster: worker "+std::to_string(peer.binding.identity.host)+": "+err);}
                else {peer.loaded=true;peer.load=std::move(load);publish();}
                changed.notify_all();
            }
            while(ok) {
                ExpertComputeRequest request;bool compute=false;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait_for(lock,std::chrono::seconds(1),[&]{return failed || stopping || peer.pending;});
                    if(failed) return;
                    if(stopping) break;
                    if(peer.pending) {request=std::move(peer.request);peer.pending=false;compute=true;peer.busy=true;}
                }
                ExpertComputeResult result;
                const auto started=std::chrono::steady_clock::now();
                ok=compute?peer.client.execute(request,result,err):peer.client.ping({},err);
                const auto elapsed=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-started).count();
                std::lock_guard<std::mutex> lock(mutex);
                peer.busy=false;peer.tx=peer.client.tx_bytes();peer.rx=peer.client.rx_bytes();
                if(!ok) {if(!failed) ++peer.failures;fault("expert cluster: worker "+std::to_string(peer.binding.identity.host)+": "+err);}
                else if(compute) {
                    ++peer.batches;peer.cpu_rows+=result.cpu_rows;peer.gpu_rows+=result.gpu_rows;peer.rpc_us+=result.total_us;
                    peer.prepare_us+=result.prepare_us;peer.submit_us+=result.submit_us;peer.drain_us+=result.drain_us;
                    peer.round_trip_us+=(uint64_t)elapsed;
                    peer.result=std::move(result);peer.done=true;changed.notify_all();
                }
            }
            if(ok && !peer.client.close(err)) {
                std::lock_guard<std::mutex> lock(mutex);if(!failed) ++peer.failures;fault("expert cluster: close failed: "+err);
            }
        } catch(const std::exception& e) {
            std::lock_guard<std::mutex> lock(mutex);if(!failed) ++peer.failures;fault(std::string("expert cluster: driver exception: ")+e.what());
        } catch(...) {
            std::lock_guard<std::mutex> lock(mutex);if(!failed) ++peer.failures;fault("expert cluster: unknown driver exception");
        }
    }
};
ExpertCluster::ExpertCluster() : state_(std::make_unique<State>()) {}
ExpertCluster::~ExpertCluster() {
    auto& s=*state_;
    {std::lock_guard<std::mutex> lock(s.mutex);s.stopping=true;s.publish();s.changed.notify_all();}
    for(auto& peer:s.peers) if(peer->driver.joinable()) peer->driver.join();
}
std::unique_ptr<ExpertCluster> ExpertCluster::connect(const std::vector<ExpertWorkerBinding>& bindings,
        const ExpertPlacement& placement,const ExpertCatalog& catalog,std::string& err,uint32_t coordinator_host) {
    if(bindings.empty() || bindings.size()>64 || !catalog.width || !catalog.picks) {
        err="expert cluster: empty or invalid bindings/catalog";return nullptr;
    }
    auto cluster=std::unique_ptr<ExpertCluster>(new ExpertCluster);auto& s=*cluster->state_;
    s.coordinator_host=coordinator_host;
    auto ordered_bindings = bindings;
    std::sort(ordered_bindings.begin(), ordered_bindings.end(), [](const auto& a, const auto& b) {
        return a.identity.host < b.identity.host;
    });
    s.width=catalog.width;s.picks=catalog.picks;
    std::map<uint32_t,size_t> indices;
    for(const auto& binding:ordered_bindings) {
        if(!indices.emplace(binding.identity.host,s.peers.size()).second) {
            err="expert cluster: duplicate bound host";return nullptr;
        }
        auto peer=std::make_unique<State::Peer>();peer->binding=binding;s.peers.push_back(std::move(peer));
    }
    std::set<ExpertKey> expected;
    for(const auto& blob:catalog.experts) if(blob.key.set==ExpertSet::Main) {
        if(!expected.insert(blob.key).second) {err="expert cluster: duplicate catalog entry";return nullptr;}
    }
    for(const auto& home:placement.owners) {
        const auto host=indices.find(home.location.host);
        if(home.key.set!=ExpertSet::Main || !expected.erase(home.key) || host==indices.end() ||
           !s.owners.emplace(home.key,host->second).second) {
            err="expert cluster: invalid or incomplete ownership";return nullptr;
        }
    }
    if(!expected.empty() || s.owners.empty()) {err="expert cluster: missing expert owners";return nullptr;}
    s.publish();
    for(auto& peer:s.peers) {
        if(!peer->stream.connect(peer->binding.endpoint,std::chrono::steady_clock::now()+std::chrono::seconds(10),err)) return nullptr;
    }
    try {
        for(auto& peer:s.peers) {auto* p=peer.get();peer->driver=std::thread([&s,p]{s.run(*p);});}
    } catch(...) {
        std::lock_guard<std::mutex> lock(s.mutex);s.fault("expert cluster: cannot start drivers");throw;
    }
    std::unique_lock<std::mutex> lock(s.mutex);
    s.changed.wait(lock,[&]{
        if(s.failed) return true;
        for(const auto& peer:s.peers) if(!peer->loaded) return false;
        return true;
    });
    if(s.failed) {err=s.error;lock.unlock();return nullptr;}
    return cluster;
}
bool ExpertCluster::execute(const ExpertComputeRequest& complete,std::vector<float>& out,std::string& err) {
    out.clear();auto& s=*state_;const auto begin=std::chrono::steady_clock::now();
    if(!validate_expert_compute(complete,err) || complete.width!=s.width || complete.picks!=s.picks ||
       complete.routes.size()!=(size_t)complete.tokens*complete.picks) {
        if(err.empty()) err="expert cluster: expected complete model geometry";
        return false;
    }
    std::unique_lock<std::mutex> lock(s.mutex);
    if(s.failed || s.stopping || s.in_flight) {err=s.failed?s.error:"expert cluster: busy or stopped";return false;}
    std::vector<ExpertComputeRequest> split(s.peers.size());
    for(size_t r=0;r<complete.routes.size();++r) {
        const auto& route=complete.routes[r];
        const auto owner=s.owners.find({ExpertSet::Main,complete.layer,route.expert});
        if(route.row!=r || owner==s.owners.end()) {err="expert cluster: row order or expert ownership mismatch";return false;}
        auto& request=split[owner->second];
        if(request.routes.empty()) {
            request.layer=complete.layer;request.width=complete.width;request.tokens=complete.tokens;request.picks=complete.picks;
            request.activations=complete.activations;
            request.q8=complete.q8;
        }
        request.routes.push_back(route);
        if (!complete.weights.empty()) request.weights.push_back(complete.weights[r]);
    }
    s.in_flight=true;
    struct Release {bool& busy;~Release(){busy=false;}} release{s.in_flight};
    std::vector<bool> used(s.peers.size());
    for(size_t i=0;i<split.size();++i) if(!split[i].routes.empty()) {
        auto& peer=*s.peers[i];used[i]=true;peer.request=std::move(split[i]);peer.done=false;peer.pending=true;
    }
    s.changed.notify_all();
    s.changed.wait(lock,[&]{
        if(s.failed) return true;
        for(size_t i=0;i<used.size();++i) if(used[i] && !s.peers[i]->done) return false;
        return true;
    });
    if(s.failed) {err=s.error;return false;}
    const bool prefill = !complete.weights.empty();
    std::vector<float> rows((size_t)complete.tokens*(prefill ? 1 : complete.picks)*complete.width);
    std::vector<bool> covered(prefill ? 0 : complete.routes.size());
    for(size_t i=0;i<used.size();++i) if(used[i]) {
        const auto& result=s.peers[i]->result;
        if (prefill) {
            std::transform(rows.begin(), rows.end(), result.values.begin(), rows.begin(), std::plus<float>{});
        } else for(size_t j=0;j<result.rows.size();++j) {
            const auto r=result.rows[j];
            if(r>=covered.size() || covered[r]) {s.fault("expert cluster: duplicate or foreign result row");err=s.error;return false;}
            covered[r]=true;
            std::copy_n(result.values.data()+j*complete.width,complete.width,rows.data()+(size_t)r*complete.width);
        }
        s.stats.cpu_rows+=result.cpu_rows;s.stats.gpu_rows+=result.gpu_rows;
    }
    for(bool present:covered) if(!present) {s.fault("expert cluster: missing result row");err=s.error;return false;}
    if (prefill && !std::all_of(rows.begin(), rows.end(), [](float x) { return std::isfinite(x); })) {
        s.fault("expert cluster: nonfinite combined partial sum");err=s.error;return false;
    }
    ++s.stats.batches;
    s.stats.wall_us+=(uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count();
    out=std::move(rows);return true;
}
ExpertClusterStats ExpertCluster::stats() const {
    std::lock_guard<std::mutex> lock(state_->mutex);return state_->stats;
}
}
