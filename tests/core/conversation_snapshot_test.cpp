#include <algorithm>
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace basalt::core;
using namespace basalt::kernels;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
struct Fixture {
    ModelGeometry g;
    QsaState state;
    std::vector<void*> device, host;
    std::array<void*,5> sources{};
    std::array<size_t,5> sizes{};

    template<class T> void alloc(T*& p, size_t n, bool pinned = false) {
        if (!n) return;
        void* raw = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&raw, n, cudaHostAllocMapped));
            host.push_back(raw);
            void* mapped = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped, raw, 0));
            p = static_cast<T*>(mapped);
        } else {
            cuda_check(cudaMalloc(&raw, n)); device.push_back(raw); p = static_cast<T*>(raw);
        }
    }
    Fixture(int fmt, int mode) {
        auto& st = state;
        st.kv_mode = mode; st.kv_int8 = fmt==kKvInt8; st.kv_q4 = fmt==kKvQ4; st.kv_hybrid = fmt==3;
        st.kv_k8v5 = fmt==5;
        st.n_pages = 24; st.n_slots = mode ? 4 : st.n_pages;
        st.max_cells = st.n_pages * 4; st.idx_pooled_rows = mode==2 ? 2 : st.max_cells/4+2;
        const size_t per = fmt==kKvQ4 ? kv_q4_bytes_per_head((int)g.head_dim) : g.head_dim*((st.kv_int8 || st.kv_hybrid) ? 1:2);
        const size_t rows = st.max_cells*g.n_head_kv, slot_rows = st.n_slots*4*g.n_head_kv;
        sizes = {rows*per, rows*per, fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0,
                 fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0, (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
        if (fmt==3) {
            sizes = {rows*per, rows*kv_q4_bytes_per_head((int)g.head_dim), rows*(g.head_dim/64)*2, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
            alloc(st.k_q,sizes[0]); alloc(st.v_q4,sizes[1]); alloc(st.k_scale,sizes[2]);
            sources[0]=st.k_q; sources[1]=st.v_q4; sources[2]=st.k_scale;
        } else if (fmt==5) {
            sizes = {rows*kv_k8v5_key_bytes_per_head(g.head_dim), rows*kv_k8v5_value_bytes_per_head(g.head_dim), 0, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
            alloc(st.k_q80,sizes[0]); alloc(st.v_q51,sizes[1]);
            sources[0]=st.k_q80; sources[1]=st.v_q51;
        } else if (fmt==kKvQ4) {
            alloc(st.k_q4,slot_rows*per); alloc(st.v_q4,slot_rows*per);
            if (mode) {alloc(st.host.k_q4,sizes[0],true); alloc(st.host.v_q4,sizes[1],true);}
            sources[0]=mode?st.host.k_q4:st.k_q4; sources[1]=mode?st.host.v_q4:st.v_q4;
        } else if (fmt==kKvInt8) {
            alloc(st.k_q,slot_rows*per); alloc(st.v_q,slot_rows*per);
            alloc(st.k_scale,slot_rows*(g.head_dim/64)*2); alloc(st.v_scale,slot_rows*(g.head_dim/64)*2);
            if (mode) {
                alloc(st.host.k_q,sizes[0],true); alloc(st.host.v_q,sizes[1],true);
                alloc(st.host.k_scale,sizes[2],true); alloc(st.host.v_scale,sizes[3],true);
            }
            sources[0]=mode?st.host.k_q:st.k_q; sources[1]=mode?st.host.v_q:st.v_q;
            sources[2]=mode?st.host.k_scale:st.k_scale; sources[3]=mode?st.host.v_scale:st.v_scale;
        } else {
            alloc(st.k_pool,slot_rows*per); alloc(st.v_pool,slot_rows*per);
            if (mode) {alloc(st.host.k_pool,sizes[0],true); alloc(st.host.v_pool,sizes[1],true);}
            sources[0]=mode?st.host.k_pool:st.k_pool; sources[1]=mode?st.host.v_pool:st.v_pool;
        }
        alloc(st.idx_pooled,sizes[4]); st.idx_pooled_stride=g.idx_key_dim; sources[4]=st.idx_pooled;
        alloc(st.page_table,st.n_pages*4);
        if (mode==1) {
            auto& m=st.map;
            m.page_table=st.page_table; m.n_blocks=st.n_pages; m.n_slots=st.n_slots;
            alloc(m.slot_block,st.n_slots*4); alloc(m.slot_stamp,st.n_slots*4); alloc(m.slot_ref,st.n_slots*4);
            alloc(m.miss_block,st.n_slots*4); alloc(m.miss_slot,st.n_slots*4); alloc(m.ctl,kKvCtlInts*4);
        } else if (mode==2) {
            kv_ring_table(st.page_table,st.n_pages,st.n_slots,nullptr);
        }
    }
    void fill(uint8_t salt) {
        for (size_t i=0;i<sources.size();++i) {
            std::vector<uint8_t> data(sizes[i]);
            for (size_t j=0;j<data.size();++j) data[j]=(uint8_t)(salt+i*31+j*7+j/257);
            if (!data.empty()) cuda_check(cudaMemcpy(sources[i],data.data(),data.size(),cudaMemcpyDefault));
        }
    }
    void fill_after(uint8_t salt, int64_t first_dirty) {
        for (size_t i=0;i<sources.size();++i) {
            const size_t offset = i == 4 ? size_t(first_dirty/4)*g.idx_key_dim*4
                                         : (sizes[i]/size_t(state.max_cells))*size_t((first_dirty/4)*4);
            if (sizes[i] > offset)
                cuda_check(cudaMemset(static_cast<uint8_t*>(sources[i])+offset, salt, sizes[i]-offset));
        }
    }
    ~Fixture() { for (void* p:device) cudaFree(p); for (void* p:host) cudaFreeHost(p); }
};
bool equal(const ConversationKv& a,const ConversationKv& b) {
    return a.k==b.k && a.v==b.v && a.k_scale==b.k_scale && a.v_scale==b.v_scale && a.pooled==b.pooled;
}

void full_session(int fmt, int mode, int experts) {
    Fixture main(fmt,mode), draft((fmt==3||fmt==5)?kKvInt8:fmt,2);
    auto& g=main.g;
    g.n_layers=4; g.n_expert=experts;
    g.ssm_state_size=2; g.ssm_v_heads=2; g.ssm_conv_channels=8;
    SessionState ss;
    ss.max_cells=96; ss.qsa_states=&main.state;
    ss.layer_hi=g.n_layers; ss.gdn_alloc=g.n_gdn_layers(); ss.qsa_alloc=g.n_qsa_layers();   // the whole-model carve
    std::string err;
    ConversationStateSizes sizes;
    check(conversation_state_sizes(g,sizes,err),"whole-session geometry sizes");
    main.alloc(ss.gdn_state,sizes.gdn); main.alloc(ss.ple_hist,sizes.ple);
    main.alloc(main.state.idx_tail,sizes.tail); main.alloc(main.state.idx_dead,sizes.dead);
    main.alloc(main.state.idx_block_pos,sizes.block_pos);
    std::vector<int32_t> ids(65);
    for (size_t i=0;i<ids.size();++i) ids[i]=(int32_t)i+1;
    std::vector<ConversationImageKey> images;
    std::vector<ConversationCheckpoint> checkpoints;
    auto fill=[&](uint8_t salt) {
        main.fill(salt); draft.fill(salt);
        for (const auto& [p,n] : std::vector<std::pair<void*,size_t>>{
                 {ss.gdn_state,sizes.gdn},{ss.ple_hist,sizes.ple},{main.state.idx_tail,sizes.tail},
                 {main.state.idx_dead,sizes.dead},{main.state.idx_block_pos,sizes.block_pos}})
            cuda_check(cudaMemset(p,salt,n));
        // A real indexer maintains its spare pooled row as a copy of idx_dead.
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
    };
    fill(13);
    ConversationCheckpoint checkpoint;
    checkpoint.ids.assign(ids.begin(),ids.begin()+3);
    check(conversation_checkpoint_save(checkpoint,ss,g,err),"save complete running checkpoint");
    {   // a deferred save equals the plain one, though the device state changes right after it is issued
        CheckpointDeferral deferral;
        check(deferral.reserve(conversation_checkpoint_bytes(ss,g),err),"reserve the deferred checkpoint buffer");
        ConversationCheckpoint deferred;
        deferred.ids=checkpoint.ids;
        check(conversation_checkpoint_save_deferred(deferral,deferred,ss,g,err) && deferral.pending()==deferred.state_a.data(),"issue deferred checkpoint save");
        cuda_check(cudaMemset(ss.gdn_state,0x5a,sizes.gdn));
        cuda_check(cudaDeviceSynchronize());
        check(deferral.finish(err) && deferral.pending()==nullptr,"finish deferred checkpoint save");
        check(deferred.state_a.size()==checkpoint.state_a.size() &&
              std::equal(deferred.state_a.begin(),deferred.state_a.end(),checkpoint.state_a.begin()) &&
              std::equal(deferred.state_b.begin(),deferred.state_b.end(),checkpoint.state_b.begin()) &&
              std::equal(deferred.state_c.begin(),deferred.state_c.end(),checkpoint.state_c.begin()) &&
              std::equal(deferred.state_d.begin(),deferred.state_d.end(),checkpoint.state_d.begin()) &&
              std::equal(deferred.state_e.begin(),deferred.state_e.end(),checkpoint.state_e.begin()),
              "deferred checkpoint bytes match the plain save");
        cuda_check(cudaMemset(ss.gdn_state,13,sizes.gdn));
        cuda_check(cudaDeviceSynchronize());
    }
    checkpoint.used = 17;
    checkpoints.push_back(std::move(checkpoint));
    const ConversationView view{ids,images,checkpoints,true};
    SavedConversation a,b,restored;
    check(conversation_snapshot_save(a,view,ss,g,draft.state,err),"capture complete A");
    check(a.checkpoints[0].used == 17,"upstream checkpoint LRU stamp survives capture");
    fill(177);
    check(conversation_snapshot_save(b,view,ss,g,draft.state,err),"capture complete B");
    check(a.live.state_d!=b.live.state_d,"different opening-state spare keys in regression fixture");
    auto bad=a; bad.kv.back().k.pop_back();
    check(conversation_snapshot_restore(bad,ss,g,draft.state,err)==ConversationRestore::invalid,
          "reject invalid late draft before any main-layer write");
    check(conversation_snapshot_save(restored,view,ss,g,draft.state,err),"capture B after refused restore");
    check(restored.live.state_a==b.live.state_a && restored.live.state_d==b.live.state_d &&
          equal(restored.kv[0],b.kv[0]) && equal(restored.kv[1],b.kv[1]),"refusal preserves all tested state");
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore complete A");
    check(conversation_snapshot_save(restored,view,ss,g,draft.state,err),"capture restored A");
    check(restored.live.state_a==a.live.state_a && restored.live.state_b==a.live.state_b && restored.live.state_c==a.live.state_c &&
          restored.live.state_d==a.live.state_d && restored.live.state_e==a.live.state_e &&
          equal(restored.kv[0],a.kv[0]) && equal(restored.kv[1],a.kv[1]),"whole-session A/B/A exactness including spare key");
    check(ss.ple_prev[0]==64 && ss.ple_prev[1]==65,"PLE token window reconstructed");
    for (int64_t dirty : {65, 3, 0}) {
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore growth fixture base");
        ConversationKvReuse reuse{a.kv,65,dirty,{}};
        const uint8_t* original = nullptr;
        reuse.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){original=p;return true;});
        main.fill_after(91,dirty); draft.fill_after(91,std::max<int64_t>(0,dirty-1));
        cuda_check(cudaMemset(ss.gdn_state,91,sizes.gdn));
        ids.resize(70);
        for (size_t i=65;i<ids.size();++i) ids[i]=int32_t(i+1);
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        SavedConversation fresh,incremental;
        check(conversation_snapshot_save(fresh,view,ss,g,draft.state,err),"full capture reference after growth or rewind");
        size_t peak=0,reused=0;
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.state,peak,err),"admit incremental capture peak");
        check(conversation_snapshot_save(incremental,view,ss,g,draft.state,err,std::move(reuse),&reused),"capture with retained pages");
        check(incremental.bytes() <= peak,"incremental allocation stays within admitted bound");
        check(incremental.live.state_a==fresh.live.state_a && incremental.live.state_b==fresh.live.state_b &&
              incremental.live.state_d==fresh.live.state_d && equal(incremental.kv[0],fresh.kv[0]) &&
              equal(incremental.kv[1],fresh.kv[1]),"incremental capture equals full capture after growth or rewind");
        check((dirty>=4)==(reused>0),"only complete unchanged pages or rows are retained");
        incremental.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){
            check(p==original,"growth never reallocates the retained payload");return true;
        });
        check(conversation_snapshot_restore(incremental,ss,g,draft.state,err)==ConversationRestore::restored,"restore segmented incremental snapshot");
        uint64_t fingerprint=0;
        check(conversation_kv_verify(incremental.kv.back(),draft.state,g,70,false,fingerprint,err),"incremental draft authoritative and ring read-back");
        ids.resize(65);
    }
    {
        // a layer split's later stage: the same image WITHOUT the draft layer's K/V (draft == nullptr)
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A before stage images");
        size_t with_draft=0,without=0;
        check(conversation_snapshot_bytes(view,ss,g,draft.state,with_draft,err) &&
              conversation_snapshot_bytes(view,ss,g,nullptr,without,err) && without<with_draft,
              "a stage image's estimate leaves the draft out");
        SavedConversation stage,stage_b,stage_back;
        check(conversation_snapshot_save(stage,view,ss,g,nullptr,err),"capture a stage image");
        check(stage.kv.size()==a.kv.size()-1 && equal(stage.kv[0],a.kv[0]) && stage.live.state_a==a.live.state_a,
              "a stage image holds the session's own layers, no draft");
        check(stage.bytes()<a.bytes(),"a stage image is smaller by the draft ring");
        check(conversation_snapshot_validate(stage,ss,g,nullptr,err),"validate a stage image without a draft");
        check(!conversation_snapshot_validate(stage,ss,g,draft.state,err),"a stage image is refused where a draft is expected");
        check(!conversation_snapshot_validate(a,ss,g,nullptr,err),"an image with a draft is refused where none is expected");
        fill(201);
        check(conversation_snapshot_save(stage_b,view,ss,g,nullptr,err),"capture another stage state");
        check(conversation_snapshot_restore(a,ss,g,nullptr,err)==ConversationRestore::invalid,
              "restoring a draft image as a stage image is refused before any write");
        check(conversation_snapshot_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.state_a==stage_b.live.state_a &&
              equal(stage_back.kv[0],stage_b.kv[0]),"the refusal left the stage untouched");
        check(conversation_snapshot_restore(stage,ss,g,nullptr,err)==ConversationRestore::restored,"restore a stage image");
        check(conversation_snapshot_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.state_a==stage.live.state_a &&
              stage_back.live.state_d==stage.live.state_d && equal(stage_back.kv[0],stage.kv[0]),"stage A/B/A exactness");
        // its retained K/V: the next park copies only what changed, and equals a full capture
        ConversationKvReuse reuse{stage.kv,65,65,{}};
        SavedConversation fresh,incremental;
        size_t peak=0,reused=0;
        check(conversation_snapshot_save(fresh,view,ss,g,nullptr,err),"full stage capture reference");
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,nullptr,peak,err),"admit an incremental stage capture");
        check(conversation_snapshot_save(incremental,view,ss,g,nullptr,err,std::move(reuse),&reused),"incremental stage capture");
        check(reused>0 && incremental.bytes()<=peak && equal(incremental.kv[0],fresh.kv[0]) &&
              incremental.live.state_a==fresh.live.state_a,"an incremental stage capture reuses pages and equals a full one");
        SavedConversation split_image=stage;
        split_image.stage_images.push_back(stage);
        check(!conversation_snapshot_validate(split_image,ss,g,draft.state,err),
              "a layer split's image is refused by the whole-session form");
        ConversationKvReuse wrong{a.kv,65,65,{}};
        check(!conversation_snapshot_capture_bytes(wrong,view,ss,g,nullptr,peak,err),"a draft image's K/V is not a stage's reuse");
    }
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A after stage images");
    check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"restore early running checkpoint");
    std::vector<uint8_t> spare(sizes.dead);
    cuda_check(cudaMemcpy(spare.data(),main.state.idx_pooled,sizes.dead,cudaMemcpyDeviceToHost));
    check(std::equal(spare.begin(),spare.end(),a.checkpoints[0].state_d.begin(),a.checkpoints[0].state_d.end()),"checkpoint rebuilds spare row over a later completed block");
    check(ss.ple_prev[0]==2 && ss.ple_prev[1]==3,"checkpoint PLE token window");
}

// An elastic state backs a prefix of its cells: a snapshot longer than that is refused, not copied past it.
void elastic_backing() {
    KvArena arena;
    std::string err;
    constexpr int64_t kMiB = 1 << 20;
    if (!arena.open({(uint64_t) kMiB}, 24, 4, err)) {
        std::printf("elastic backing: skipped (%s)\n", err.c_str());
        return;
    }
    check(arena.map(4, err) && arena.cells() >= 4 && arena.cells() < 65,"back a short prefix");
    Fixture f(kKvInt8,0);
    f.fill(13);
    cuda_check(cudaDeviceSynchronize());
    ConversationKv image;
    check(conversation_kv_save(image,f.state,f.g,65,true,err),"snapshot a long conversation");
    f.state.kv_arena=&arena;
    check(!conversation_kv_restore(image,f.state,f.g,65,true,err) && err.find("backed")!=std::string::npos,
          "restore past the backed cells is refused");
    ConversationKv again;
    check(!conversation_kv_save(again,f.state,f.g,65,true,err),"save past the backed cells is refused");
    check(arena.map(65,err) && conversation_kv_restore(image,f.state,f.g,65,true,err),"restore once the cells are backed");
    check(conversation_kv_restore(image,f.state,f.g,3,true,err)==false,"a shorter extent than the image is incompatible");
    f.state.kv_arena=nullptr;
}
}

// The bytes one section of a layer's block occupies, and where it sits inside the block: sections run K, V, K scale,
// V scale, pooled rows, per layer, in the order the block file's section table records.
uint64_t block_section_bytes(const ConversationRate& r, int section, int64_t row_cells, int64_t block_cells) {
    return section < 4 ? r.cell[section] * (uint64_t) block_cells
                       : r.row * (uint64_t) (block_cells / row_cells);
}

uint64_t block_section_offset(const std::vector<ConversationRate>& rates, int64_t row_cells, int64_t block_cells,
                              size_t layer, int section) {
    uint64_t off = 0;
    for (size_t i = 0; i < layer; ++i)
        for (int k = 0; k < 5; ++k) off += block_section_bytes(rates[i], k, row_cells, block_cells);
    for (int k = 0; k < section; ++k) off += block_section_bytes(rates[layer], k, row_cells, block_cells);
    return off;
}

// Where the same cells sit in the whole image of that layer: cells are `unit` apart, a pooled row `unit` apart over
// the rows the extent has.
uint64_t whole_section_offset(const ConversationRate& r, int section, int64_t row_cells, int64_t cell_start) {
    return (section < 4 ? r.cell[section] : r.row) * (uint64_t) (section < 4 ? cell_start : cell_start / row_cells);
}

const ConversationBuffer* section_buffer(const ConversationKv& image, int section) {
    switch (section) {
        case 0: return &image.k;
        case 1: return &image.v;
        case 2: return &image.k_scale;
        case 3: return &image.v_scale;
        default: return &image.pooled;
    }
}

bool section_holds(const ConversationBuffer& buf, uint64_t at, const uint8_t* bytes, uint64_t n, const char* label) {
    if (n == 0) return true;
    if (at + n > buf.size()) { std::fprintf(stderr, "FAIL: %s (section shorter than its rates)\n", label); return false; }
    std::vector<uint8_t> got(n);
    return buf.read(got.data(), at, n) && std::memcmp(got.data(), bytes, n) == 0;
}

// The park of a restored session against the park it replaces, over the pooled rows the extent actually has: a
// whole-image park carries one row past those, the spare the next partial indexer row accumulates into, and a
// streamed park writes only the extent's own rows.
bool parked_pools_equal(const ConversationKv& from, const ConversationKv& into, uint64_t pooled_bytes) {
    if (!(from.k == into.k && from.v == into.v && from.k_scale == into.k_scale && from.v_scale == into.v_scale))
        return false;
    if (pooled_bytes > from.pooled.size() || pooled_bytes > into.pooled.size()) return false;
    if (!pooled_bytes) return true;
    std::vector<uint8_t> got((size_t) pooled_bytes);
    return from.pooled.read(got.data(), 0, pooled_bytes) &&
           section_holds(into.pooled, 0, got.data(), pooled_bytes, "pooled rows");
}

// What a streamed park puts back: a session that never held the cells takes the same blocks and the same tail the
// park drew, and parks out byte-identical to the whole-image park it replaces.  The save half - blocks and tail
// tiling an extent into the whole image's buffers - is pinned in conversation_validation_test; this is the mirror,
// over device pools, where the page spans and the resident refill live.
void streamed_cell_restore_parity(int fmt, int mode) {
    const bool index = mode != 2;
    const int64_t ib = qsa_real_shapes().idx_block;
    Fixture fa(fmt, mode), fb(fmt, mode);
    auto& g = fa.g;
    fa.fill(13);
    fb.fill(29);
    cuda_check(cudaDeviceSynchronize());

    for (const auto& bc_upto : {std::pair<int64_t, int64_t>{16, 96}, {16, 20}, {20, 96}, {4, 65}}) {
        const int64_t bc = bc_upto.first, upto = bc_upto.second;
        if (upto > fa.state.max_cells || upto < bc || bc % ib) continue;
        std::string err;
        ConversationKv whole_a, whole_b;
        check(conversation_kv_save(whole_a, fa.state, g, upto, index, err), "parked restore: whole park layer 0");
        check(conversation_kv_save(whole_b, fb.state, g, upto, index, err), "parked restore: whole park layer 1");

        ConversationRate r0{}, r1{};
        check(conversation_kv_rates(fa.state, g, upto, index, r0, err), "parked restore: rates layer 0");
        check(conversation_kv_rates(fb.state, g, upto, index, r1, err), "parked restore: rates layer 1");
        const std::vector<ConversationRate> rates{r0, r1};
        const std::vector<ConversationKvLayer> layers{{&fa.state, index}, {&fb.state, index}};

        uint64_t block_bytes = 0;
        for (size_t i = 0; i < rates.size(); ++i)
            for (int k = 0; k < 5; ++k) block_bytes += block_section_bytes(rates[i], k, ib, bc);
        // A block's slot is a few tens of KiB at these extents.  Putting a bound on it here is the test's own
        // precondition - a sum of this size means the rates or the geometry went wrong - and it is the bound the
        // compiler's object-size analysis needs before it will accept the value-fills of the slots below.
        if (block_bytes == 0 || block_bytes > (1ull << 24)) {
            check(false, "a block's slot stays within its fixture");
            return;
        }

        const int64_t tail_from = upto / bc * bc;
        const int64_t n_blocks = tail_from / bc;
        std::vector<std::vector<uint8_t>> blocks((size_t) n_blocks);
        for (int64_t b = 0; b < n_blocks; ++b) {
            blocks[(size_t) b].assign(block_bytes, 0xA5);
            check(conversation_kv_block_save(blocks[(size_t) b].data(), layers.data(), layers.size(), g, rates, ib,
                                             b * bc, bc, upto, err),
                  "parked restore: a block is drawn for the round trip");
        }

        ConversationKv tail_a, tail_b;
        if (tail_from < upto) {
            check(conversation_kv_save_tail(tail_a, fa.state, g, tail_from, upto, index, err), "parked restore: tail 0");
            check(conversation_kv_save_tail(tail_b, fb.state, g, tail_from, upto, index, err), "parked restore: tail 1");
        }

        // The seam rejects a range that is not whole, does not reach past the conversation, and does not mix rates
        // with layers.
        {
            std::vector<uint8_t> slot(block_bytes);
            check(!conversation_kv_block_save(slot.data(), layers.data(), layers.size(), g, rates, ib, 1, bc, upto, err),
                  "parked restore: an unaligned cell range is refused");
            check(!conversation_kv_block_save(slot.data(), layers.data(), layers.size(), g, rates, ib, 0, upto + bc,
                                              upto, err),
                  "parked restore: a range past the K/V extent is refused");
            check(!conversation_kv_block_save(slot.data(), layers.data(), layers.size(), g, {r0}, ib, 0, bc, upto, err),
                  "parked restore: a rate per layer is required");
        }

        // A layer the seam cannot read from a pool - a batch-spec draft's, captured whole by its owner - contributes a
        // copy of its own image slice, and is refused on the restore half.
        {
            const std::vector<ConversationKvLayer> with_host{{&fa.state, index}, {nullptr, false, &whole_b}};
            for (int64_t b = 0; b < n_blocks; ++b) {
                std::vector<uint8_t> slot(block_bytes, 0x5C);
                check(conversation_kv_block_save(slot.data(), with_host.data(), with_host.size(), g, rates, ib, b * bc,
                                                 bc, upto, err),
                      "parked restore: a host-resident layer's block is drawn");
                for (int k = 0; k < 5; ++k) {
                    const uint64_t n = block_section_bytes(r1, k, ib, bc);
                    check(section_holds(*section_buffer(whole_b, k), whole_section_offset(r1, k, ib, b * bc),
                                        slot.data() + block_section_offset(rates, ib, bc, 1, k), n,
                                        "parked restore: host-resident slice equals its image"),
                          "parked restore: host-resident slice equals its image");
                }
            }
            std::vector<uint8_t> slot(block_bytes);
            check(!conversation_kv_block_restore(slot.data(), with_host.data(), with_host.size(), g, rates, ib, 0, bc,
                                                 upto, err),
                  "parked restore: a host-resident layer is not restored through the seam");
        }

        // The restore half: another session of the same layout, never holding these cells, takes the same blocks and
        // the same tail, and parks out byte-identical.
        Fixture da(fmt, mode), db(fmt, mode);
        da.fill(177);
        db.fill(211);
        cuda_check(cudaDeviceSynchronize());
        const std::vector<ConversationKvLayer> into{{&da.state, index}, {&db.state, index}};
        for (int64_t b = 0; b < n_blocks; ++b) {
            std::vector<uint8_t> slot = blocks[(size_t) b];
            check(conversation_kv_block_restore(slot.data(), into.data(), into.size(), g, rates, ib, b * bc, bc, upto,
                                                err),
                  "parked restore: a block is restored");
        }
        if (tail_from < upto) {
            check(conversation_kv_restore_tail(tail_a, da.state, g, tail_from, upto, index, err), "parked restore: tail 0 in");
            check(conversation_kv_restore_tail(tail_b, db.state, g, tail_from, upto, index, err), "parked restore: tail 1 in");
        }
        check(conversation_kv_settle(da.state, g, upto, err), "parked restore: resident refill after the last block");
        check(conversation_kv_settle(db.state, g, upto, err), "parked restore: resident refill, second layer");
        cuda_check(cudaDeviceSynchronize());
        ConversationKv back_a, back_b;
        check(conversation_kv_save(back_a, da.state, g, upto, index, err), "parked restore: park the restored session");
        check(conversation_kv_save(back_b, db.state, g, upto, index, err), "parked restore: park it, second layer");
        // Where the extent fills its last pooled row there is no spare to leave out, and the two parks match in full;
        // where it does not, the spare is the only byte a streamed park may not carry.
        const uint64_t rows = (uint64_t) ((upto + ib - 1) / ib);
        const bool whole_rows = upto % ib != 0;
        check(whole_rows ? equal(whole_a, back_a) : parked_pools_equal(whole_a, back_a, rows * r0.row),
              "parked restore: the restored session parks out byte-identical");
        check(whole_rows ? equal(whole_b, back_b) : parked_pools_equal(whole_b, back_b, rows * r1.row),
              "parked restore: the restored session parks out byte-identical, second layer");
    }
}

int main() {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    elastic_backing();
    for (int fmt : std::array<int,5>{kKvF16,kKvInt8,kKvQ4,3,5}) for (int mode : {0,1,2}) {
        if ((fmt==3 || fmt==5) && mode!=0) continue;
        Fixture f(fmt,mode);
        if (fmt==3 || fmt==5) {
            std::string err;
            ConversationKv invalid;
            for (int unsupported : {1,2}) {
                f.state.kv_mode=unsupported;
                check(conversation_kv_bytes(f.state,f.g,9,true)==0,"hybrid streaming/ring rejected without block-mover abort");
                check(!conversation_kv_save(invalid,f.state,f.g,9,true,err),"hybrid streaming/ring capture fails closed");
            }
            f.state.kv_mode=0;
        }
        {
            std::string err;
            ConversationKv invalid;
            for (const int64_t bad : {-1LL, 97LL, (long long) std::numeric_limits<int64_t>::max()}) {
                check(!conversation_kv_save(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid save extent before allocation");
                check(!conversation_kv_restore(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid restore extent before copying");
                check(conversation_kv_bytes(f.state,f.g,bad,mode!=2)==0,"invalid extent cannot overflow byte estimate");
            }
        }
        for (int64_t upto : {0,1,3,4,5,63,64,65,96}) {
            const bool index=mode!=2;
            std::string err;
            f.fill(13);
            ConversationKv a,b,restored;
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(a,f.state,f.g,upto,index,err),"save A");
            check(a.bytes()==conversation_kv_bytes(f.state,f.g,upto,index),"size estimate equals snapshot payload");
            f.fill(177);
            check(conversation_kv_save(b,f.state,f.g,upto,index,err),"save B");
            check(upto==0 || !equal(a,b),"fixture changes state");
            check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"restore A over B");
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(restored,f.state,f.g,upto,index,err),"read back restored A");
            check(equal(a,restored),"A/B/A byte-exact K/V and indexer state");
            uint64_t fingerprint = 0;
            check(conversation_kv_verify(a,f.state,f.g,upto,index,fingerprint,err),"verify restored authoritative and resident bytes without rewriting them");
            {
                Fixture h(fmt,mode);   // another session of the same layout: A copied into it on the device
                h.fill(177);
                cuda_check(cudaDeviceSynchronize());
                check(conversation_kv_copy(f.state,h.state,f.g,upto,index,err),"copy A into another session");
                cuda_check(cudaDeviceSynchronize());
                ConversationKv copied;
                check(conversation_kv_save(copied,h.state,h.g,upto,index,err),"read back the copy");
                check(equal(a,copied),"device copy byte-exact K/V and indexer state");
                uint64_t copied_fp = 0;
                check(conversation_kv_verify(a,h.state,h.g,upto,index,copied_fp,err),"verify the copy's authoritative and resident bytes");
            }
            if (mode==1) {
                std::vector<int32_t> table((size_t)f.state.n_pages);
                cuda_check(cudaMemcpy(table.data(),f.state.page_table,table.size()*4,cudaMemcpyDeviceToHost));
                check(std::all_of(table.begin(),table.end(),[](int32_t x){return x==-1;}),"stale VRAM pages invalidated");
            }
            if (mode==2 && upto>0) {
                const auto s=qsa_real_shapes();
                const int64_t b1=(upto+s.page_size-1)/s.page_size,b0=std::max<int64_t>(0,b1-f.state.n_slots);
                const size_t block=kv_block_bytes(s,fmt)/2;
                // Codes and scales are separate in INT8; check code bytes here.
                const size_t code_block=fmt==kKvInt8 ? s.page_size*s.n_head_kv*s.head_dim : block;
                const void* slots=fmt==kKvQ4?(void*)f.state.k_q4:fmt==kKvInt8?(void*)f.state.k_q:(void*)f.state.k_pool;
                std::vector<uint8_t> got(code_block);
                for (int64_t page=b0;page<b1;++page) {
                    cuda_check(cudaMemcpy(got.data(),(const uint8_t*)slots+(page%f.state.n_slots)*code_block,code_block,cudaMemcpyDeviceToHost));
                    std::vector<uint8_t> expected(code_block);
                    check(a.k.read(expected.data(), page*code_block, code_block),"read segmented expected draft page");
                    check(got == expected,"draft ring contains restored pages");
                }
            }
            auto bad=a; bad.head_dim++;
            check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject incompatible geometry");
            if (fmt==kKvInt8) {
                // INT8 K/V saved through the Hadamard rotation (KV_ROT=1) never restores into a state
                // without it, nor the reverse
                f.state.kv_rot=true;
                ConversationKv rotated;
                check(conversation_kv_save(rotated,f.state,f.g,upto,index,err),"save rotated INT8");
                check(!conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image into a rotated state rejected");
                f.state.kv_rot=false;
                check(!conversation_kv_restore(rotated,f.state,f.g,upto,index,err),"rotated image into an unrotated state rejected");
                check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image still restores");
            }
            if (!a.k.empty()) {
                bad=a; bad.k.pop_back();
                check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject malformed payload");
            }
        }
    }
    for (int fmt : {kKvF16,kKvInt8,kKvQ4}) for (int mode : {0,1,2}) streamed_cell_restore_parity(fmt,mode);
    for (int fmt : {kKvF16,kKvInt8,kKvQ4}) for (int mode : {0,1}) for (int experts : {256,512})
        full_session(fmt,mode,experts);
    for (int experts : {256,512}) {
        full_session(3,0,experts);
        full_session(5,0,experts);
    }
    std::printf("conversation_snapshot_test: %d checks passed\n",checks);
}
