#include "worker.hpp"
#include "worker_probe.hpp"
#include "worker_telemetry.hpp"
#include "basalt/core/expert_connection.hpp"
#include "basalt/core/expert_resources.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"

#include <charconv>
#include <cstdio>
#include <map>
#include <sstream>
#include <cstring>

namespace basalt::program::cli {
namespace {
int fail(const std::string& err) { basalt::log::error("worker", "%s", err.c_str()); return 2; }
std::string load_json(const core::ExpertLoadReport& r) {
    std::ostringstream out;
    out<<"{\"status\":"<<(uint32_t)r.status<<",\"weights_ready\":"<<(r.status==core::ExpertLoadStatus::Loaded?"true":"false")
       <<",\"source_bytes\":"<<r.source_bytes<<",\"verified_samples\":"<<r.verified_samples<<",\"peak_rss_bytes\":"<<r.peak_rss_bytes
       <<",\"elapsed_ms\":"<<r.elapsed_ms<<",\"pools\":[";
    for(size_t i=0;i<r.pools.size();++i) {
        const auto& p=r.pools[i];
        out<<(i?",":"")<<"{\"gpu\":"<<p.gpu<<",\"experts\":"<<p.experts<<",\"allocation_bytes\":"<<p.bytes
           <<",\"source_bytes\":"<<p.source_bytes<<",\"reserve_bytes\":"<<p.reserved<<",\"available_before\":"<<p.before
           <<",\"available_after\":"<<p.after<<",\"minimum_available\":"<<p.minimum<<"}";
    }
    out<<"]}"; return out.str();
}
class ResidentWeights final:public core::ExpertWeightLoader,public core::ExpertWorkerExecutor {
public:
    ResidentWeights(const std::string& path,const model::ModelAdapter& adapter,const core::ExpertCatalog& catalog,
                    const std::vector<core::ExpertHostBudget>& hosts,const core::ExpertPlacement& placement,
                    core::ExpertWorkerIdentity identity,uint64_t file_bytes)
        :path_(path),adapter_(adapter),catalog_(catalog),hosts_(hosts),placement_(placement),identity_(identity),file_bytes_(file_bytes) {}
    bool load(const std::atomic<bool>& cancel,core::ExpertLoadReport& report,std::string& err) override {
        report={}; report.status=core::ExpertLoadStatus::Refused;
        core::ExpertLoadPlan plan;
        bool ok=verify(err) && core::expert_load_plan(file_bytes_,catalog_,hosts_,placement_,identity_.host,plan,err);
        if(ok) {
            store_=std::make_unique<core::ExpertStore>(path_,std::move(plan));
            executor_=adapter_.expert_executor(path_,*store_,err);
            ok=executor_ && store_->load(cancel,report,err);
            if(ok && !verify(err)) { store_->unload(); report.status=core::ExpertLoadStatus::Failed; ok=false; }
        }
        std::printf("{\"event\":\"load-result\",\"runtime_ready\":false,\"load\":%s}\n",load_json(report).c_str());
        return ok;
    }
    bool execute(const core::ExpertComputeRequest& r,const std::atomic<bool>& cancel,core::ExpertComputeResult& result,std::string& err) override {
        if(!executor_ || !store_ || !store_->ready()) {err="worker: weights not admitted";return false;}
        return executor_->execute(r,cancel,result,err);
    }
    void unload() noexcept override {executor_.reset();if(store_) store_->unload();}
private:
    bool verify(std::string& err) {
        core::ModelFile file;
        core::ExpertCatalog catalog;
        if(!file.open(path_,err)) return false;
        if(file.range("meta").size()>(16u<<20)) { err="worker metadata exceeds 16 MiB"; return false; }
        if(!file.load_meta(err)) return false;
        const auto result=adapter_.expert_catalog(path_,catalog);
        if(!result.ok()) { err=result.message; return false; }
        core::ExpertWorkerIdentity now;
        if(!core::expert_worker_identity(file,catalog,hosts_,identity_.host,now,err)) return false;
        if(core::encode_expert_identity(now)!=core::encode_expert_identity(identity_)) {
            err="worker: model identity changed while loading"; return false;
        }
        return true;
    }
    std::string path_;
    const model::ModelAdapter& adapter_;
    const core::ExpertCatalog& catalog_;
    const std::vector<core::ExpertHostBudget>& hosts_;
    const core::ExpertPlacement& placement_;
    core::ExpertWorkerIdentity identity_;
    uint64_t file_bytes_;
    std::unique_ptr<core::ExpertStore> store_;
    std::unique_ptr<core::ExpertWorkerExecutor> executor_;
};
}
int worker_subcommand(int argc,char** argv,bool check) {
    std::map<std::string,std::string> args;
    bool load=false,compute=false,allow_remote=false,once=false;
    for (int i=2;i<argc;++i) {
        const std::string arg=argv[i];
        if (arg=="--help" || arg=="-h") {
            std::printf("basalt worker --listen IPv4:PORT --model PACK --resources JSON --host ID [--allow-remote] [--once]\n"
                        "basalt worker-check --connect IPv4:PORT --model PACK --resources JSON --host ID [--load|--execute]\n"
                        "--load checks assigned resident weights and releases them on close; no inference readiness.\n");
            std::printf("--execute also checks native expert rows at four window widths and all token positions.\n");
            return 0;
        }
        if (!check && arg=="--allow-remote" && !allow_remote) { allow_remote=true; continue; }
        if (!check && arg=="--once" && !once) { once=true; continue; }
        if(arg=="--load" && check && !load) { load=true; continue; }
        if(arg=="--execute" && check && !compute) {compute=true;continue;}
        if ((arg!="--model" && arg!="--resources" && arg!="--host" && arg!=(check?"--connect":"--listen")) ||
            args.count(arg) || i+1==argc) return fail("invalid, duplicate or incomplete worker option");
        args[arg]=argv[++i];
    }
    load=load || compute;
    if (args.size()!=4) return fail("worker requires endpoint, --model, --resources and --host");
    uint32_t host=0;
    const auto& text=args["--host"];
    const auto parsed=std::from_chars(text.data(),text.data()+text.size(),host);
    if (parsed.ec!=std::errc{} || parsed.ptr!=text.data()+text.size()) return fail("invalid worker host ID");
    std::string err;
    platform::TcpEndpoint endpoint;
    if (!platform::parse_tcp_endpoint(args[check?"--connect":"--listen"],endpoint,err)) return fail(err);
    if (!check && !allow_remote && endpoint.address.rfind("127.",0) != 0)
        return fail("listening beyond loopback requires --allow-remote on a trusted private network");
    std::vector<core::ExpertHostBudget> resources;
    if (!core::read_expert_resources(args["--resources"],resources,err)) return fail(err);
    core::ModelFile file;
    if (!file.open(args["--model"],err)) return fail(err);
    if (file.range("meta").size()>(16u<<20)) return fail("worker metadata exceeds 16 MiB");
    if (!file.load_meta(err)) return fail(err);
    const auto* kv=file.meta().get("gguf_kv");
    const auto* arch=kv?kv->get("general.architecture"):nullptr;
    const auto* adapter=model::find_adapter(arch && arch->is_string()?arch->s:"");
    if (!adapter) return fail("worker model architecture unavailable");
    core::ExpertCatalog catalog;
    const auto read=adapter->expert_catalog(args["--model"],catalog);
    if (!read.ok()) return fail(read.message);
    core::ExpertWorkerIdentity identity;
    core::ExpertPlacement placement;
    if (!core::expert_worker_identity(file,catalog,resources,host,identity,err,&placement)) return fail(err);
    try {
        platform::TcpStream stream;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        if (check) {
            if (!stream.connect(endpoint,deadline,err)) return fail(err);
            core::ExpertControlReport report;
            const auto requests=compute?expert_compute_probes(catalog,placement,host):std::vector<core::ExpertComputeRequest>{};
            if(compute && requests.empty()) return fail("worker: no owned experts for compute probes");
            std::map<std::pair<uint32_t,uint32_t>,std::vector<float>> reference;
            const auto observe=[&](const core::ExpertComputeSample& sample,std::string& detail) {
                const auto& r=sample.request;const auto& result=sample.result;
                for(size_t i=0;i<r.routes.size();++i) {
                    const auto key=std::make_pair(r.layer,r.routes[i].expert);const auto* values=result.values.data()+i*r.width;
                    if(r.tokens==1) reference[key]=std::vector<float>(values,values+r.width);
                    else if(!reference.count(key) || std::memcmp(reference.at(key).data(),values,r.width*4)) {
                        detail="worker: expert output depends on batch width or token position";return false;
                    }
                }
                const auto request=core::encode_expert_compute(r),output=core::encode_expert_result(result);
                const size_t offset=48+result.rows.size()*4;
                std::printf("{\"event\":\"expert-result\",\"layer\":%u,\"tokens\":%u,\"picks\":%u,\"rows\":%zu,\"cpu_rows\":%u,\"gpu_rows\":%u,\"round_trip_us\":%.3f,\"total_us\":%llu,\"prepare_us\":%llu,\"submit_us\":%llu,\"drain_us\":%llu,\"request_sha256\":\"%s\",\"output_sha256\":\"%s\",\"runtime_ready\":false}\n",
                    r.layer,r.tokens,r.picks,result.rows.size(),result.cpu_rows,result.gpu_rows,sample.round_trip_us,
                    (unsigned long long)result.total_us,(unsigned long long)result.prepare_us,(unsigned long long)result.submit_us,(unsigned long long)result.drain_us,
                    core::sha256_hex(core::sha256(request.data(),request.size())).c_str(),core::sha256_hex(core::sha256(output.data()+offset,output.size()-offset)).c_str());
                return true;
            };
            if (!core::check_expert_control(stream,identity,report,err,load,requests,observe)) {
                if(report.load.status!=core::ExpertLoadStatus::None)
                    std::printf("{\"event\":\"worker-load\",\"runtime_ready\":false,\"load\":%s}\n",load_json(report.load).c_str());
                return fail(err);
            }
            std::printf("{\"event\":\"worker-check\",\"handshake_ok\":true,\"runtime_ready\":false,\"host\":%u,\"pack_sha256\":\"%s\",\"owners_sha256\":\"%s\",\"owned_experts\":%llu,\"owned_bytes\":%llu,\"samples\":[",
                host,core::sha256_hex(identity.pack).c_str(),core::sha256_hex(identity.owners).c_str(),
                (unsigned long long)identity.expert_count,(unsigned long long)identity.expert_bytes);
            for (size_t i=0;i<report.samples.size();++i) std::printf("%s{\"bytes\":%llu,\"round_trip_us\":%.3f}",i?",":"",(unsigned long long)report.samples[i].bytes,report.samples[i].round_trip_us);
            std::printf("],\"released_on_close\":true,\"computed_batches\":%zu,\"load\":%s,\"hardware\":%s}\n",requests.size(),load_json(report.load).c_str(),
                report.sampled?core::expert_telemetry_json(report.telemetry).c_str():"null");
        } else {
            platform::TcpListener listener;
            basalt::log::warn("worker", "no password, authentication or encryption. Use only a trusted private network");
            if (!listener.open(endpoint,err)) return fail(err);
            std::printf("{\"event\":\"listening\",\"port\":%u,\"host\":%u,\"runtime_ready\":false}\n",(unsigned)listener.port(),host);
            do {
                err.clear();
                if (!listener.accept(stream, once ? deadline : platform::TcpDeadline::max(), err)) return fail(err);
                ResidentWeights weights(args["--model"],*adapter,catalog,resources,placement,identity,file.file_bytes());
                WorkerTelemetry metrics(host);
                const bool ok = core::serve_expert_control(stream,identity,err,&weights,&weights,[&]{return metrics.sample();});
                stream.close();
                if (!ok) {
                    if (once) return fail(err);
                    basalt::log::warn("worker", "coordinator disconnected: %s", err.c_str());
                }
                std::printf("{\"event\":\"closed\",\"runtime_ready\":false}\n");
            } while (!once);
        }
    } catch (const std::exception& e) { return fail(std::string("worker control failed: ")+e.what()); }
    return 0;
}
}  // namespace basalt::program::cli
