#include "basalt/core/expert_store.hpp"
#include "loader_test_fixture.hpp"
#include <cstring>

using namespace basalt::core;
using namespace loader_test;
int main() {
    if(!has_device()) return 77;
    TestFile file(24ull<<20);
    ExpertCatalog catalog{{{{ExpertSet::Main,3,0},(8ull<<20)+17,4099},
                           {{ExpertSet::Main,3,1},65536,9ull<<20},
                           {{ExpertSet::Main,4,0},(8ull<<20)+13,10ull<<20},
                           {{ExpertSet::Main,4,1},999,19ull<<20},
                           {{ExpertSet::Draft,5,0},999,20ull<<20}}};
    std::vector<ExpertHostBudget> hosts{{0,{1ull<<30,0},{{0,{1ull<<30,0}}}},{1,{1ull<<30,0},{}}};
    ExpertPlacement placement;
    placement.owners={{{ExpertSet::Main,3,0},{0,-1}},{{ExpertSet::Main,3,1},{0,0}},
                      {{ExpertSet::Main,4,0},{0,0}},{{ExpertSet::Main,4,1},{1,-1}}};
    ExpertLoadPlan plan;
    std::string err;
    check(expert_load_plan(file.bytes.size(),catalog,hosts,placement,0,plan,err),"store load plan");
    std::atomic<bool> cancel{false};
    ExpertLoadReport report;
    ExpertStore store(file.path,plan);
    check(!store.ready() && !store.expert(catalog.experts[0].key).data,"no pointer before commit");
    for(int repeat=0;repeat<2;++repeat) {
        check(store.load(cancel,report,err),err.c_str());
        check(store.ready() && report.status==ExpertLoadStatus::Loaded && report.verified_samples==7,"all assigned blobs verified before commit");
        uint64_t total=0;
        for(const auto& entry:plan.entries) {
            total+=entry.bytes;
            const auto* pointer=store.expert(entry.key).data;
            check(pointer!=nullptr,"owned expert published");
            if(!pointer) continue;
            std::vector<uint8_t> actual(entry.bytes);
            if(plan.pools[entry.pool].gpu<0) {
                cudaPointerAttributes attributes{};
                check(cudaPointerGetAttributes(&attributes,pointer)==cudaSuccess && attributes.type==cudaMemoryTypeHost,"RAM is page locked");
                std::memcpy(actual.data(),pointer,actual.size());
            } else check(cudaMemcpy(actual.data(),pointer,actual.size(),cudaMemcpyDeviceToHost)==cudaSuccess,"full GPU readback");
            check(!std::memcmp(actual.data(),file.bytes.data()+entry.file_offset,actual.size()),"full assigned payload equals source");
        }
        check(report.source_bytes==total,"only assigned source bytes counted");
        check(!store.expert(catalog.experts[3].key).data && !store.expert(catalog.experts[4].key).data,"unowned and draft never published");
        store.unload(); store.unload();
        check(!store.ready() && !store.expert(catalog.experts[0].key).data,"unload retracts all pointers and is idempotent");
    }
    cancel.store(true);
    check(!store.load(cancel,report,err) && report.status==ExpertLoadStatus::Cancelled && !store.ready(),"pre-cancelled store stays empty");
    cancel.store(false);
    auto impossible=plan;
    for(auto& pool:impossible.pools) if(pool.gpu>=0) pool.reserved=UINT64_MAX;
    ExpertStore refused(file.path,impossible);
    check(!refused.load(cancel,report,err) && report.status==ExpertLoadStatus::Refused && !refused.ready(),"live admission refuses before weights publish");
    ExpertStore missing(file.path+".missing",plan);
    check(!missing.load(cancel,report,err) && !missing.ready(),"missing source stays empty");
    auto bad_read=plan;
    bad_read.entries.back().file_offset=file.bytes.size()+4096;
    ExpertStore rollback(file.path,bad_read);
    check(!rollback.load(cancel,report,err) && report.status==ExpertLoadStatus::Failed && !rollback.ready() &&
          !rollback.expert(plan.entries.front().key).data,"read failure rolls back every allocated pool");
    check(store.load(cancel,report,err),"fresh load succeeds after refusal and rollback");
    store.unload();
    std::printf("expert store: %d failures\n",fails);
    return fails?1:0;
}
