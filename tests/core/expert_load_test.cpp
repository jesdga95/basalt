#include "basalt/core/expert_load_plan.hpp"
#include "basalt/core/expert_load_wire.hpp"
#include <algorithm>
#include <cstdio>

using namespace basalt::core;
namespace {
int failures=0;
void check(bool ok,const char* what) { if(!ok) { std::printf("FAIL: %s\n",what); ++failures; } }
}
int main() {
    std::string err;
    constexpr uint64_t page=2ull<<20;
    ExpertCatalog catalog{{{{ExpertSet::Main,3,0},65,4096},{{ExpertSet::Main,3,1},257,8192},
                           {{ExpertSet::Main,4,0},100,12288},{{ExpertSet::Draft,5,0},999,16384}}};
    std::vector<ExpertHostBudget> hosts{{0,{8192,4096},{{1,{page+4096,4096}}}},
                                       {1,{8192,4096},{}}};
    ExpertPlacement placement;
    placement.owners={{{ExpertSet::Main,3,0},{0,-1}},{{ExpertSet::Main,3,1},{0,1}},
                      {{ExpertSet::Main,4,0},{1,-1}}};
    ExpertLoadPlan plan;
    check(expert_load_plan(20000,catalog,hosts,placement,0,plan,err),"compile assigned main experts");
    check(plan.entries.size()==2 && plan.pools.size()==2,"exclude draft and other host");
    check(plan.pools[0].gpu==-1 && plan.pools[0].bytes==4096 && plan.pools[0].source_bytes==65 &&
          plan.pools[1].gpu==1 && plan.pools[1].bytes==page && plan.pools[1].source_bytes==257,"charge physical pool pages once");
    check(plan.entries[0].file_offset==4096 && plan.entries[1].file_offset==8192,"absolute source offsets");
    const auto good=plan;
    std::vector<ExpertLiveMemory> live{{-1,kExpertLoadStartupRam+8192},{1,page+4096}};
    check(admit_expert_load(plan,live,err),"exact live boundary accepted");
    --live[0].available;
    check(!admit_expert_load(plan,live,err),"RAM startup overhead enforced");
    ++live[0].available; --live[1].available;
    check(!admit_expert_load(plan,live,err),"GPU reserve cannot be spent");
    ++live[1].available; live.push_back(live[1]);
    check(!admit_expert_load(plan,live,err),"duplicate live pool refused");
    check(!admit_expert_load(plan,{{-1,UINT64_MAX}},err),"missing GPU refused");
    plan.pools[0].bytes=UINT64_MAX;
    check(!admit_expert_load(plan,{{-1,UINT64_MAX},{1,UINT64_MAX}},err),"RAM sum overflow refused");
    auto bad_hosts=hosts; bad_hosts[0].gpus[0].memory.available=4096+512;
    check(!expert_load_plan(20000,catalog,bad_hosts,placement,0,plan,err) && plan.entries.empty(),"sub-page snapshot refuses transactionally");
    check(!expert_load_plan(8200,catalog,hosts,placement,0,plan,err),"truncated source refused");
    auto bad=catalog; bad.experts[1].file_offset=UINT64_MAX-5;
    check(!expert_load_plan(UINT64_MAX,bad,hosts,placement,0,plan,err),"source addition overflow refused");
    bad=catalog; bad.experts[1].file_offset=4100;
    check(!expert_load_plan(20000,bad,hosts,placement,0,plan,err),"overlapping source ranges refused");
    auto replica=placement; replica.replicas.push_back({{ExpertSet::Main,3,0},{1,-1}});
    check(!expert_load_plan(20000,catalog,hosts,replica,0,plan,err),"unbound replicas refused");
    check(!expert_load_plan(20000,catalog,hosts,placement,99,plan,err),"unknown host refused");
    check(expert_load_plan(20000,catalog,hosts,placement,1,plan,err) && plan.pools.size()==1 &&
          plan.pools[0].source_bytes==100,"second host loads only its owner");
    auto extra=hosts; extra.push_back({2,{0,0},{}});
    check(expert_load_plan(20000,catalog,extra,placement,2,plan,err) && plan.entries.empty(),"empty host has no weight allocation");

    ExpertLoadReport report;
    report.status=ExpertLoadStatus::Loaded; report.source_bytes=322; report.verified_samples=2;
    report.peak_rss_bytes=123456; report.elapsed_ms=17;
    for(const auto& p:good.pools) report.pools.push_back({p.gpu,(uint32_t)p.experts,p.bytes,p.source_bytes,p.reserved,10000000,9000000,8000000});
    const auto bytes=encode_expert_load_report(report);
    ExpertLoadReport decoded;
    check(decode_expert_load_report(bytes,decoded,err) && encode_expert_load_report(decoded)==bytes,"report exact round trip");
    for(size_t cut=0;cut<bytes.size();++cut) {
        auto short_bytes=bytes; short_bytes.resize(cut);
        check(!decode_expert_load_report(short_bytes,decoded,err) && decoded.status==ExpertLoadStatus::None,"truncated reports never publish");
    }
    for(int mode=0;mode<8;++mode) {
        auto malformed=bytes;
        if(mode==0) malformed[0]=0;
        if(mode==1) malformed[0]=5;
        if(mode==2) malformed[4]=66;
        if(mode==3) malformed.push_back(0);
        if(mode==4) malformed[8]++;
        if(mode==5) { malformed[40]=0; malformed[41]=0; malformed[42]=0; malformed[43]=128; }
        if(mode==6) std::copy_n(malformed.begin()+40,4,malformed.begin()+96);
        if(mode==7) std::fill_n(malformed.begin()+56,8,255);
        check(!decode_expert_load_report(malformed,decoded,err),"malformed report refused");
    }
    for(auto status:{ExpertLoadStatus::Refused,ExpertLoadStatus::Cancelled,ExpertLoadStatus::Failed}) {
        report.status=status; report.source_bytes=0;
        check(decode_expert_load_report(encode_expert_load_report(report),decoded,err),"partial failure report round trip");
    }
    report.status=ExpertLoadStatus::Loaded; report.source_bytes=322;
    for(int mode=0;mode<3;++mode) {
        auto bad_report=report;
        if(mode==0) bad_report.pools[0].minimum=bad_report.pools[0].reserved-1;
        if(mode==1) bad_report.pools[0].minimum=bad_report.pools[0].before+1;
        if(mode==2) bad_report.pools[0].before=bad_report.pools[0].bytes+bad_report.pools[0].reserved-1;
        check(!decode_expert_load_report(encode_expert_load_report(bad_report),decoded,err),"successful report must preserve memory admission");
    }
    std::printf("expert load plan/report: %d failures\n",failures);
    return failures?1:0;
}
