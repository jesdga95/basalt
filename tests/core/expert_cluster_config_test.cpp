#include "basalt/core/expert_cluster.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include <cstdio>

using namespace basalt;
namespace {
int failures=0;
void check(bool ok,const char* label) {if(!ok){std::printf("FAIL: %s\n",label);++failures;}}
std::string quoted(const std::string& text) {
    std::string out="\"";for(char c:text) {if(c=='\\' || c=='\"') out+='\\';out+=c;}return out+'\"';
}
bool write(const std::string& path,const std::string& text) {
    const int fd=platform::open_write_utf8(path);if(fd<0) return false;
    const bool ok=platform::pwrite_all(fd,text.data(),text.size(),0);platform::close_fd(fd);return ok;
}
}
int main() {
    const auto dir=platform::temp_dir()+"/basalt-cluster-config-"+std::to_string(platform::process_id());
    check(platform::make_dirs(dir),"scratch directory");
    const auto resources=dir+"/resources.json",config=dir+"/cluster.json";
    check(write(resources,R"({"schema":1,"hosts":[{"host":7,"ram":{"available":1024,"reserved":64},"gpus":[]}]})"),"resources");
    const std::string worker=R"({"host":7,"endpoint":"127.0.0.1:12345"})";
    const auto document=[&](const std::string& workers,const std::string& extra="") {
        return "{\"schema\":2,\"coordinator_host\":7,\"resources\":"+quoted(resources)+",\"workers\":["+workers+"]"+extra+"}";
    };
    core::ExpertClusterConfig parsed;std::string err;
    const auto read=[&](const std::string& text) {check(write(config,text),"write configuration");return core::read_expert_cluster(config,parsed,err);};
    check(read(document(worker)) && parsed.workers.size()==1 && parsed.workers[0].host==7 &&
          parsed.workers[0].endpoint.port==12345 && parsed.resources.size()==1 && parsed.coordinator_host==7,"valid exact schema");
    for(const std::string value:{"8","-1","true","4294967296","\"host\""}) {
        auto text=document(worker);const auto at=text.find("\"coordinator_host\":7");
        text.replace(at,20,"\"coordinator_host\":"+value);
        check(!read(text) && parsed.workers.empty(),"invalid coordinator host publishes nothing");
    }
    for(const auto& text:{document(""),document(worker+","+worker),document(worker,",\"extra\":0"),
        document(R"({"host":8,"endpoint":"127.0.0.1:12345"})"),
        document(R"({"host":-1,"endpoint":"127.0.0.1:12345"})"),
        document(R"({"host":4294967296,"endpoint":"127.0.0.1:12345"})"),
        document(R"({"host":7,"endpoint":"example.invalid:12345"})"),
        document(R"({"host":7,"endpoint":"127.0.0.1:0"})"),
        document(R"({"host":7,"endpoint":"127.0.0.1:12345","extra":0})")}) {
        check(!read(text) && parsed.workers.empty() && parsed.resources.empty(),"malformed config publishes no partial state");
    }
    std::string too_many=worker;for(int i=1;i<65;++i) too_many+=","+worker;
    check(!read(document(too_many)),"truncated JSON arrays refused");
    check(!read(std::string((1u<<20)+1,' ')),"oversized config refused");
    check(platform::remove_file(config) && platform::remove_file(resources) && platform::remove_file(dir),"cleanup");
    std::printf("expert cluster config: %d failures\n",failures);return failures?1:0;
}
