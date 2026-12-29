// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"
#include "models/mistral5/residency.hpp"
#include "basalt/platform/process.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/context_room.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <iterator>

namespace basalt::models::mistral5 {
namespace {

// What the start takes after the plan beside the KV pool and the shared scratch (the experts' hand-off, the kernel modules
// a first window loads): the pool's first pages map after it, above the VRAM reserve.
constexpr uint64_t kModuleRoom = 256ull << 20;
// The tier's admission constants and kLayerSlotWeights live in pack.hpp so ExpertTier and TpExpertStore share them.

bool automatic_placement(const model::LoadRequest& req) {
    return automatic_vram_placement(req.expert_cache, req.diag_tier_frozen, req.diag_tier_vram, req.diag_tier_ram);
}

bool automatic_copies(const model::LoadRequest& req) {
    return req.gpus.mode == program::GpuMode::One && automatic_placement(req);
}

// The lendable tail is only usable when the KV array can back lazily (VMM); an eagerly backed
// array would have to fit the whole context beside the copies at startup. Any failure (no cards,
// no device, unsupported VMM, device restore) means no grant: the full reserve is the safe sizing.
bool vmm_lazy_ok(const model::LoadRequest& req) {
    if (req.gpus.cards.empty()) return false;
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    const int dev = req.gpus.cards[0].device;
    if (dev == cur) return core::vmm::supported();
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    const bool ok = core::vmm::supported();
    return cudaSetDevice(cur) == cudaSuccess && ok;
}

}  // namespace

int verify_window_rows(const model::LoadRequest& req, int drafts) {
    // A single slot drafting kMaxDrafts verifies kSoloRows rows on one card, on a tensor pair and beside a peer alike.
    if (req.sessions <= 1 && drafts == kMaxDrafts &&
        (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Tensor ||
         req.gpus.mode == program::GpuMode::Peer))
        return kSoloRows;
    return kRows;
}

Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b) {
    Sizing z;
    z.slots = std::max(1, req.sessions);
    z.batch_rows = z.slots > 1 ? std::max(kRows, model::batch_window_rows(z.slots, drafts + 1, kBatchCap)) : 0;
    z.verify_rows = verify_window_rows(req, drafts);
    const bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const uint64_t full_row = cell_bytes(g, kv, mtp);
    const uint64_t idx_row = (uint64_t) (g.sdsa_layers() + (mtp ? 1 : 0)) * ((kIdxRowBytes + 15ull) & ~15ull);
    const uint64_t vram_row = kv_host_vmm ? idx_row : full_row;
    z.kv_per_token = vram_row;
    z.kv_host_bytes = kv_host_vmm && full_row > idx_row ? (full_row - idx_row) * (uint64_t) context : 0;
    z.cells = vram_row * (uint64_t) context + (uint64_t) z.slots * (4ull << 20);
    // Admission and the pool still count the whole context. Automatic copies can use the unbacked
    // tail past the default context; Session::ensure returns segments as the cells map. A peer
    // primary with roomy RAM homes is copies-only (0 main-card homes; plan_homes homes places on
    // the main card only when RAM falls short, and those placements keep the tier's lend guards),
    // so the same lendable tail applies there; the temporary decode copies gated by
    // automatic_copies stay single-card only. The VMM probe runs last, inside the slot/context
    // guards, so ineligible starts never touch the device.
    const bool peer_auto = req.gpus.mode == program::GpuMode::Peer && automatic_placement(req);
    if (req.kv_floor == 0 && context > kDefaultContext && z.slots == 1 && (automatic_copies(req) || (peer_auto && vmm_lazy_ok(req))))
        z.lendable = vram_row * (uint64_t) (context - kDefaultContext);
    const uint64_t state = slot_bytes(g, mtp, z.verify_rows);
    const uint64_t state_slack = kv_host_vmm ? (uint64_t) z.slots * (4ull << 20) : 0;
    const uint64_t all_states = (uint64_t) z.slots * state + state_slack;
    z.pool = z.cells + all_states;
    const uint64_t tail_cache = kv_host_vmm
                                    ? (uint64_t) z.slots * ((uint64_t) g.sdsa_layers() * kv_tail_layer_bytes(kv) +
                                                            (mtp ? kv_tail_layer_bytes(KvFmt::Bf16) : 0))
                                    : 0;
    const uint64_t need_states = kv_host_vmm ? all_states : core::policy::slot_state_room(state, z.slots, req.diag_tier_frozen);
    z.need = z.cells + need_states + tail_cache + batch_bytes(g, z.batch_rows, z.verify_rows, context) + kModuleRoom;
    uint64_t one_each = 0;
    for (const ExpertLayer& el : layers) {
        const uint64_t aligned = (el.blob_bytes + 255) / 256 * 256;
        z.slot = std::max(z.slot, aligned);
        one_each += aligned;
    }
    // One text session budgets the full KV beside homes. The image encoder can borrow copies, never fixed homes.
    if (req.vision || z.slots > 1 || req.gpus.cards.size() > 1 ||
        core::policy::staging_possible(free_b, one_each, 2 * z.slot, g.n_expert))
        z.prompt_room = PromptPath::reserve_bytes(g, context);
    z.fill_prompt_room = req.gpus.cards.size() <= 1;
    return z;
}

core::ExpertTier::Reserve tier_reserve(const Sizing& sizing) {
    core::ExpertTier::Reserve res;
    res.copies = sizing.need - sizing.lendable;
    // Prompt buffers for at least an 8K-row chunk and staging for a layer's two-ahead copies of off-card experts.
    res.homes = sizing.need + sizing.prompt_room;
    res.per_off = sizing.prompt_room ? 2 * sizing.slot : 0;
    // Elastic ext_ copy slots live inside the idle prompt workspace during decode and are shrunk on demand by
    // PromptPath::begin(), so beside_homes reserves only the session/KV/scratch room (not the 8K prompt chunk). Beside a
    // second card a prompt closes all of them, and loads them again before its first token: the prompt room stays free there.
    const uint64_t room = sizing.fill_prompt_room ? res.copies : res.homes;
    res.beside_homes = room > kModuleRoom ? room - kModuleRoom : 0;
    res.modules = kModuleRoom;
    return res;
}

uint64_t vhead_bytes(const Geometry& g, const std::vector<ExpertLayer>& experts, const Sizing& sizing,
                     int expert_cache, uint64_t free, uint64_t reserve) {
    if (experts.empty() || !basalt::kernels::mx_vhead_supported(g.n_embd, g.n_vocab, 1)) return 0;
    const uint64_t slot = sizing.slot, layers = experts.size();
    const uint64_t bytes = basalt::kernels::mx_vproxy_bytes(g.n_embd, g.n_vocab) + basalt::kernels::mx_vhead_scratch_bytes();
    uint64_t room = sizing.need + (uint64_t) g.n_used * layers * slot;   // the fewest slots the tier opens with
    if (expert_cache > 0) {   // a given count, with what the tier keeps free beside homes (the larger of its reserves)
        const uint64_t n = std::min<uint64_t>((uint64_t) expert_cache / layers, (uint64_t) g.n_expert);
        const core::ExpertTier::Reserve res = tier_reserve(sizing);
        room = std::max(room, res.homes + ((uint64_t) g.n_expert - n) * res.per_off + n * layers * slot);
    }
    return free >= room + reserve + bytes ? bytes : 0;
}

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    if (tp2_) {   // the second card's work on its own thread, then the first card's, then the pair's sync objects
        tp_abort_all();
        if (stream_[0]) cudaStreamSynchronize(stream_[0]);
        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                if (stream_[1]) cudaStreamSynchronize(stream_[1]);
                batch_[1].reset();
                for (cudaEvent_t e : {fork_ev_[1], join_ev_[1]})
                    if (e) cudaEventDestroy(e);
                if (side_[1]) cudaStreamDestroy(side_[1]);
                if (stream_[1]) cudaStreamDestroy(stream_[1]);
            });
        }
        batch_[0].reset();
        tp_prompt_.reset();
        for (cudaEvent_t e : {fork_ev_[0], join_ev_[0]})
            if (e) cudaEventDestroy(e);
        if (side_[0]) cudaStreamDestroy(side_[0]);
        if (stream_[0]) cudaStreamDestroy(stream_[0]);
        tp_experts_.reset();
        for (basalt::kernels::TpSync* p : {tp_pf_, tp_mtp_, tp_lat_, tp_dec_}) basalt::kernels::tp_sync_free(p);
        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                for (void* p : dev_[1]) cudaFree(p);
                dev_[1].clear();
            });
            tp_worker_->stop();
        }
        for (void* p : dev_[0]) cudaFree(p);
        if (dctx_row_host_) cudaFreeHost(dctx_row_host_);
        if (dctx_host_) cudaFreeHost(dctx_host_);
        if (embd_host_) cudaFreeHost(embd_host_);
        if (fd_ >= 0) platform::close_fd(fd_);
        return;
    }
    if (stream_[0]) cudaStreamSynchronize(stream_[0]);
    batch_[0].reset();
    prompt_.reset();
    for (cudaEvent_t e : {fork_ev_[0], join_ev_[0]})
        if (e) cudaEventDestroy(e);
    if (side_[0]) cudaStreamDestroy(side_[0]);
    if (stream_[0]) cudaStreamDestroy(stream_[0]);
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    if (dctx_host_) cudaFreeHost(dctx_host_);
    for (void* p : dev_[0]) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tp2_ ? nullptr : tier_.get(); }

bool Mistral5Model::experts_off() const {
    return tp2_ ? (tp_experts_ && tp_experts_->off_card()) : (experts_ && experts_->off_card());
}

std::string& draft_vocab_file() {
    static std::string path;
    return path;
}

std::string& tensor_link_mode() {
    static std::string mode;
    return mode;
}

// The MTP head's tokens: --draft-vocab, else the shipped list (one for another vocabulary is skipped); `none` or no list
// leaves the whole head. The list's leading multiple of 16 tokens (the most used first) get their rows on the card, gathered
// from the head at attach.
std::string read_draft_ids(int V, std::vector<int32_t>& ids, std::string& path, std::string& note) {
    path = draft_vocab_file();
    ids.clear();
    note.clear();
    const bool given = !path.empty();
    if (path == "none") return "";
    if (!given) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    if (const std::string e = spec::read_draft_vocab(path, given, V, V, 16, ids, note); !e.empty()) return "--draft-vocab " + path + ": " + e;
    ids.resize(ids.size() / 16 * 16);
    return "";
}

uint64_t draft_head_bytes(const Geometry& g, size_t ids) {
    const int64_t rows = ids ? (int64_t) ids + kDraftCtxRows : (int64_t) g.n_vocab;
    uint64_t sum = core::cuda_malloc_bytes(basalt::kernels::mx_screen_bytes((int) g.n_embd, rows));
    if (ids)
        sum += core::cuda_malloc_bytes(mx8_bytes(rows, g.n_embd)) + core::cuda_malloc_bytes((uint64_t) rows * 4) +
               core::cuda_malloc_bytes((uint64_t) kDraftCtxRows * 4);
    return sum;
}

bool Mistral5Model::draft_vocab(std::string& err) {
    const int V = (int) pack_.geo.n_vocab;
    std::vector<int32_t> ids;
    std::string path, note;
    if (const std::string e = read_draft_ids(V, ids, path, note); !e.empty()) {
        err = e;
        return false;
    }
    if (ids.empty()) {
        basalt::log::info("basalt mistral5", "draft head: the whole vocabulary%s%s", note.empty() ? "" : " (the list is ",
                          note.empty() ? "" : (note + ")").c_str());
        return true;
    }
    // spare rows after the list's: a request's tokens the list lacks (draft_ctx). Until given a token they repeat the
    // list's last row and token, which ties lose to the row itself.
    dbase_ = (int64_t) ids.size();
    dctx_.init(V, ids.data(), dbase_, kDraftCtxRows, kDraftCtxPromptRows);
    ids.resize((size_t) (dbase_ + kDraftCtxRows), ids.back());
    const int64_t n = (int64_t) ids.size(), K = head_[0].K;
    auto* w = static_cast<uint8_t*>(device_buf(mx8_bytes(n, K)));
    auto* map = static_cast<int32_t*>(device_buf((uint64_t) n * 4));
    if (!w || !map || cudaMemcpy(map, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    if (!(dctx_ids_[0] = static_cast<int32_t*>(device_buf((uint64_t) kDraftCtxRows * 4))) ||
        cudaMallocHost((void**) &dctx_host_, (size_t) kDraftCtxRows * 4) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    dhead_[0] = {w, n, K};
    dmap_[0] = map;
    basalt::log::info("basalt mistral5", "draft head: %lld of %d tokens (%s, %.0f MiB)", (long long) n, V, path.c_str(),
                      (double) mx8_bytes(n, K) / 1048576.0);
    return true;
}

void Mistral5Model::draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream) {
    if (tp2_) {
        draft_ctx_tp2(prompt, n, pick);
        return;
    }
    if (!dctx_.on() || !head_screen_[0]) return;
    const std::lock_guard<std::mutex> lock(dctx_mu_);
    if (prompt) dctx_.prompt(prompt, n);
    if (pick >= 0) dctx_.note(pick);
    const int64_t at = dbase_ + dctx_.rows();
    const std::vector<int32_t> ids = dctx_.take(prompt ? 1 : kDraftCtxMin, 1);
    if (ids.empty()) return;
    const int64_t k = (int64_t) ids.size(), rb = (int64_t) mx8_bytes(1, head_[0].K);
    const cudaStream_t s = (cudaStream_t) stream;
    // the rows first, then the map: a draft read in between scores a token's row as its old token, some token's own row
    // staged in page-locked memory at the rows' own offset, so the copy never holds the host back
    std::copy(ids.begin(), ids.end(), dctx_host_ + (at - dbase_));
    cudaMemcpyAsync(dctx_ids_[0] + (at - dbase_), dctx_host_ + (at - dbase_), (size_t) k * 4, cudaMemcpyHostToDevice, s);
    kernels::gather_rows(head_[0].w, rb, dctx_ids_[0] + (at - dbase_), k, const_cast<uint8_t*>(dhead_[0].w) + at * rb, s);
    basalt::kernels::mx_screen_pack_rows(dhead_[0].w, (int) head_[0].K, dhead_[0].rows, at, k, head_screen_[0], s);
    cudaMemcpyAsync(dmap_[0] + at, dctx_ids_[0] + (at - dbase_), (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
}

void* Mistral5Model::device_buf(uint64_t bytes, int rank) {
    void* p = nullptr;
    if (rank == 0) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        dev_[0].push_back(p);
        return p;
    }
    tp_worker_->run([&] {   // the second card's allocations on its own thread
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
        }
    });
    if (p) dev_[1].push_back(p);
    return p;
}

void* Mistral5Model::dense_buf(uint64_t bytes) {
    const uint64_t aligned = (bytes + 255) & ~uint64_t(255);
    if (aligned > dense_arena_bytes_ - dense_at_) return nullptr;
    void* p = dense_arena_ + dense_at_;
    dense_at_ += aligned;
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, file, err)) && (p.write = small(n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err) && mx8(b + "attn_out", E, qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, reads, file, w.sh_up, err) && mx8(b + "shexp_down", E, sf, reads, file, w.sh_down, err);
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    if (!req.adapters.empty()) {   // read before any weight moves
        if (req.gpus.mode == program::GpuMode::Tensor) return {model::Status::Error, core::refuse_settings(kNoAdapters)};
        if (!bank_.read(adapter_places(pack_.geo), req.adapters, err)) return {model::Status::Error, core::refuse_settings("--adapter: " + err)};
        pack_.geo.adapter_rank = std::max(1, bank_.max_rank());
    }
    flags_ = req;
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them, so the tier leaves them out
    // (idea from #3131 by Amekn)
    if (pack_.geo.mtp_layers == 0 || req.spec < 2) pack_.experts.resize((size_t) pack_.geo.n_moe);
    cudaGetDevice(&device_);
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    kv_host_vmm_ = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    if (req.kv_host_vmm && !kv_host_vmm_)
        basalt::log::warn("basalt mistral5", "--kv-resident host requested, but host NUMA VMM is unavailable; using VRAM KV cells");
    const Geometry& g = pack_.geo;
    local_geo_ = g;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    const bool tensor = req.gpus.cards.size() > 1 && req.gpus.mode == program::GpuMode::Tensor;
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer && !tensor)
        return fail("a second card runs in --gpu-mode peer or --gpu-mode tensor");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::duplicate_fd(pack_.file.file()->fd());
    if (fd_ < 0) return fail("cannot duplicate the descriptor for " + path);
    const int file = reads.file_fd(fd_);
    if (tensor) return plan_tp2(req, reads, file);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    // Pack all dense weights into one 256-byte-aligned arena to avoid per-tensor 2 MiB CUDA allocation rounding.
    {
        const bool want_mtp = g.mtp_layers > 0 && req.spec >= 2;
        std::string missing;
        dense_arena_bytes_ = dense_weight_bytes(pack_, want_mtp, missing);
        if (!missing.empty()) return fail(missing + " is missing");
        dense_arena_ = static_cast<uint8_t*>(device_buf(dense_arena_bytes_));
        if (!dense_arena_) return fail("out of device memory for dense weights");
        dense_at_ = 0;
    }
    if (!mx8("output", V, E, reads, file, head_[0], err) ||
        !(output_norm_[0] = small("output_norm", (uint64_t) E, reads, file, err)) ||
        !(readout_[0] = small("readout", kStreams, reads, file, err)))
        return fail(err);

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_[0].assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[0][i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !mx8(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) || !mx8(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!mx8(b + "gdp_in", in_rows, E, reads, file, d.in, err) || !mx8(b + "gdp_out", E, gs.out_cols(), reads, file, d.out, err) ||
                !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, file, d.ab, err) ||
                !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(b, w.b.moe, reads, file, w.moe, err))
                return fail(err);
        }
    }
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && req.spec >= 2) {
        MtpWeights& m = mtp_w_[0];
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, file, m.moe, err))
            return fail(err);
        mtp_ = true;
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
        if (!draft_vocab(err)) return fail(err);
        // the drafts pick from the draft head through a 2-bit copy of its rows: the rows near the copy's best scored exactly
        const int64_t dv = dmap_[0] ? dhead_[0].rows : V;
        if (!basalt::kernels::mx_screen_supported((int) E) ||
            !(head_screen_[0] = (uint8_t*) device_buf(basalt::kernels::mx_screen_bytes((int) E, dv))))
            return fail("the draft head's 2-bit copy: " + std::to_string(basalt::kernels::mx_screen_bytes((int) E, dv) >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "draft head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) dv,
                          (double) basalt::kernels::mx_screen_bytes((int) E, dv) / (1 << 20));
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights in page-locked RAM; an encode borrows its buffers from the expert tier's slots
    if (req.vision) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, err, platform::ram_reserve())) return fail("vision: " + err);
        basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                          "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) ImageEncoder::region_bytes(g) / (double) kGiB);
    }

    if (adapters() != nullptr && (!bank_.upload(err) || !bank_.holds(0, (int64_t) g.blocks.size(), true, err))) return fail(err);

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    program::log_vram_reserve("basalt mistral5", reserve);
    // the KV pool: one conversation of the whole context's cells and every slot's own state (a few allocation granules
    // each beside), or expanded and held from start when --kv-pool N|full is requested.
    const Sizing sz = size_start(g, kv_, mtp_, drafts_, want, req, pack_.experts, free_b);
    slots_ = sz.slots;
    batch_rows_ = sz.batch_rows;
    verify_rows_ = sz.verify_rows;
    const uint64_t slot_fixed = slot_bytes(g, mtp_, verify_rows_) > (64ull << 20)
                                    ? slot_bytes(g, mtp_, verify_rows_) - (64ull << 20)
                                    : 0;
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : (2ull << 20);
    const core::KvFloorShape floor_shape =
        kv_floor_shape("", g, kv_, mtp_, slots_, want, kv_host_vmm_, slot_fixed,
                       (uint64_t) reserve.mib * kMiB + (sz.need > sz.cells ? sz.need - sz.cells : 0), gran);
    uint64_t pool_budget = sz.pool;
    if (req.kv_floor != 0) pool_budget = std::max(pool_budget, floor_shape.plan.bytes(req.kv_floor));
    kv_pool_[0].pool.set_budget(pool_budget);
    const uint64_t need = sz.need, cells = sz.cells;
    reserve_mib_ = reserve.mib;
    basalt::log::info("basalt mistral5", "%d slot%s: KV pool %.0f MiB (cells %.0f%s, a slot's state %.0f), shared scratch %.0f MiB",
                      slots_, slots_ > 1 ? "s" : "", (double) kv_pool_[0].pool.budget() / 1048576.0, (double) cells / 1048576.0,
                      kv_host_vmm_ ? " host-VMM" : "", (double) slot_bytes(g, mtp_, verify_rows_) / 1048576.0,
                      (double) batch_bytes(g, batch_rows_, verify_rows_, want) / 1048576.0);
    const uint64_t reserved = (uint64_t) reserve.mib * kMiB;
    if (req.kv_floor == 0 && need + reserved > free_b)
        return {model::Status::Error, core::refuse_settings(models::context_room_refusal(want, need + reserved, reserved, free_b))};
    ctx_ = want;
    // the verify head's 2-bit copy (mx_vhead), before the KV floor and tier take the card
    if (vhead_bytes(g, pack_.experts, sz, req.expert_cache, free_b, (uint64_t) reserve.mib * kMiB) > 0) {
        const size_t pb = basalt::kernels::mx_vproxy_bytes((int) E, V);
        vproxy_[0] = static_cast<uint8_t*>(device_buf(pb));
        vhead_scr_ = vproxy_[0] ? device_buf(basalt::kernels::mx_vhead_scratch_bytes()) : nullptr;
        if (!vhead_scr_) return fail("the verify head's 2-bit copy: " + std::to_string(pb >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "verify head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) V, (double) pb / (double) kMiB);
    }
    if (req.kv_floor != 0 && !core::hold_kv_floor(kv_pool_[0], req.kv_floor, floor_shape, pool_budget, err))
        return {model::Status::Error, err};
    if (!open_tier(req, sz, reads, err)) return fail(err);
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = (int) pack_.experts.size();
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_name(kv_), mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const uint64_t slot = sizing.slot;
    const int layers = (int) pack_.experts.size();
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.lead_quantizer = true;   // the decode experts' activations: bk::native_quantize_q8_1 (session_forward.cpp)
    s.n_layers = layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.relu2 = g.clamp;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.keep_homes = req.mmap_experts;
    s.visit_reads = true;   // the doorbell's thread computes a window's misses, the lookups follow a window later (TierExperts)
    if (req.mmap_experts) {
        s.diag_tier_ram = 0;   // keep VRAM homes pinned, back all off-card experts directly from MappedFile (0 pinned RAM)
        basalt::log::info("basalt mistral5", "mmap-experts: VRAM homes pinned, off-card experts backed by mmap (0 pinned RAM)");
    }
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.peer_reserves_mib = req.peer_reserves_mib;
    s.peer_split = req.gpus.cards.size() > 2;   // with several second cards, each holds a share of every layer
    // Prompt passes stage every off-card expert. Leave room on the peer to map the RAM sources.
    if (req.gpus.cards.size() == 2 && !req.peer_reserve_given && req.peer_reserves_mib.empty() &&
        req.peer_reserve_mib == model::flag_default::peer_reserve_mib && !req.resident_budget && s.diag_tier_ram < 0) {
        const uint64_t unit = slot * layers;
        const uint64_t bytes = unit * (g.n_expert + 1);   // one swap spare per layer
        s.peer_prefill_reserve_bytes = core::host_vmm_peer_reserve(req.gpus.cards[1].device, req.peer_reserve_mib * kMiB, bytes, unit);
        if (s.peer_prefill_reserve_bytes)
            basalt::log::info(s.area.c_str(), "peer headroom for prompt copies: %.1f MiB extra",
                              (double) s.peer_prefill_reserve_bytes / kMiB);
    }
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.lead_copies = true;
    s.shared_ram_ok = true;  // pool replicas may share one canonical RAM expert region (ExpertTier gates it)
    if (layers == (int) std::size(kLayerSlotWeights) || layers == (int) std::size(kLayerSlotWeights) - 1)   // the drafter's block last
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + layers);
    if (g.mtp_layers > 0 && layers == g.n_moe) {   // no drafter: the profile still ranks the drafter's layer too, which the tier drops
        s.profile_layers = g.n_moe + 1;
        s.profile_layer_lo = 0;
    }
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    if (sizing.kv_host_bytes > 0) {
        const uint64_t kv_host = sizing.kv_host_bytes;
        s.host.bytes = [kv_host] { return kv_host; };
        reads.planned_ram_bytes += kv_host;
    }
    s.sparse_down = true;
    // The final layer is the drafter. Its weights keep the pack layout.
    if (slots_ == 1 && mtp_ && req.gpus.cards.size() <= 1 && g.n_moe == 28 && layers == g.n_moe + 1 &&
        g.n_expert == 512 && g.n_used == 10 && (req.expert_cache <= 0 || req.diag_tier_frozen))
        s.mxfp4_sector_layers = g.n_moe;
    if (req.gpus.cards.size() <= 1 && req.expert_cache <= 0 && !req.diag_tier_frozen &&
        req.diag_tier_ram < 0 && req.diag_tier_vram < 0)
        s.weight_home_copies = true;
    if (req.gpus.cards.size() <= 1 && !req.diag_tier_frozen && req.diag_tier_ram < 0 && req.diag_tier_vram < 0)
        s.prefer_copy_on_cold_tie = s.refill_beside_windows = true;
    if (cudaHostAlloc((void**) &tier_rows_, (size_t) window_rows() * g.n_used * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    s.kv_floor_bytes = kv_pool_[0].reservoir.owned_bytes();
    s.kv_floor_one_conv = kv_pool_[0].floor_one_conv;
    core::PeerExperts::set_capacity(window_rows() * g.n_used);   // a second card takes a whole window's pairs in one launch
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    prompt_reserve_bytes_ = sizing.prompt_room;
    core::ExpertTier::Reserve res = tier_reserve(sizing);
    const uint64_t keep = platform::ram_reserve();
    if (platform::HostMemory hm; platform::host_available_memory(hm)) tier_ram_room_ = core::ram_tier_room(hm, keep, true, core::plan_reserve(keep) - keep);
    kv_host_bytes_ = sizing.kv_host_bytes;
    tier_ram_room_ -= std::min(tier_ram_room_, kv_host_bytes_);   // host KV cells are backed only as a conversation grows
    if (kv_pool_[0].reservoir.owned_bytes() > 0) res.caches = sizing.cells;
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

bool Mistral5Model::init_kv_pool_tp2(int64_t kv_floor, int64_t want, bool kv_host_vmm, uint64_t base_kv, uint64_t slot_fixed,
                                     uint64_t non_kv0, uint64_t non_kv1, uint64_t reserve_b, uint64_t& need0,
                                     uint64_t& need1, std::string& err) {
    if (kv_floor == 0) {
        kv_pool_[0].pool.set_budget(base_kv);
        kv_pool_[1].pool.set_budget(base_kv);
        need0 = base_kv + non_kv0;
        need1 = base_kv + non_kv1;
        return true;
    }
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : (2ull << 20);
    const core::KvFloorShape s0 =
        kv_floor_shape("CUDA" + std::to_string(device_), local_geo_, kv_, mtp_, slots_, want, kv_host_vmm, slot_fixed,
                       non_kv0 + reserve_b, gran, idx_sharded_);
    const core::KvFloorShape s1 =
        kv_floor_shape("CUDA" + std::to_string(dev1_), local_geo_, kv_, mtp_, slots_, want, kv_host_vmm, slot_fixed,
                       non_kv1 + reserve_b, gran, idx_sharded_);
    const uint64_t budget = std::max(base_kv, s0.plan.bytes(kv_floor));
    kv_pool_[0].pool.set_budget(budget);
    kv_pool_[1].pool.set_budget(budget);
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    tp_worker_->run_pair(
        [&] { ok0 = core::hold_kv_floor(kv_pool_[0], kv_floor, s0, budget, e0, /*defer=*/true); },
        [&] { ok1 = core::hold_kv_floor(kv_pool_[1], kv_floor, s1, budget, e1, /*defer=*/true); });
    if (!ok0 || !ok1) {
        err = !ok0 ? e0 : e1;
        return false;
    }
    if (!core::check_kv_floors({{&kv_pool_[0], 0}, {&kv_pool_[1], 0}}, err)) return false;
    const uint64_t h0 = kv_pool_[0].reservoir.owned_bytes(), h1 = kv_pool_[1].reservoir.owned_bytes();
    need0 = (budget > h0 ? budget - h0 : 0) + non_kv0;
    need1 = (budget > h1 ? budget - h1 : 0) + non_kv1;
    return true;
}

bool Mistral5Model::pack_paired_downs(int rank, std::string& err) {
    if (slots_ > 1) return true;   // batch windows can exceed 32 rows; keep paired layout for solo windows
    namespace mx = basalt::prefill::mxfp8;
    auto fits = [](const Mx8& m) {
        if (!m.w || m.rows != 3072 || (m.K != 2048 && m.K != 4096 && m.K != 6144 && m.K != 12288)) return false;
        return mx::dense_paired_shape_fits(m.K, m.rows, m.w);
    };
    size_t max_b = 0;
    auto check_m = [&](const Mx8& m) {
        if (fits(m)) max_b = std::max(max_b, mx8_bytes(m.rows, m.K));
    };
    for (const BlockWeights& b : blocks_[rank]) {
        if (b.b.kind == Kind::Mlp) check_m(b.down);
        if (b.moe.layer >= 0) check_m(b.moe.sh_down);
    }
    if (mtp_) check_m(mtp_w_[rank].moe.sh_down);
    if (max_b == 0) return true;
    void* scr = nullptr;
    const size_t sb = max_b + 64;
    if (cudaMalloc(&scr, sb) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory packing paired MXFP8 down weights";
        return false;
    }
    bool ok = true;
    auto pack_m = [&](Mx8& m) {
        if (!ok || !fits(m)) return;
        bool packed = false;
        if (!kernels::native_mxfp8_pairs(const_cast<uint8_t*>(m.w), (int) m.K, scr, sb, packed)) {
            err = "paired MXFP8 down pack failed";
            ok = false;
            return;
        }
        m.paired = packed;
    };
    for (BlockWeights& b : blocks_[rank]) {
        if (b.b.kind == Kind::Mlp) pack_m(b.down);
        if (b.moe.layer >= 0) pack_m(b.moe.sh_down);
    }
    if (mtp_) pack_m(mtp_w_[rank].moe.sh_down);
    cudaFree(scr);
    return ok;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (tp2_) return attach_tp2(sessions);
    std::string err;
    const bool decode_copies = automatic_copies(req) && !req.reproducible;
    if (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, decode_copies, err)))
        return {model::Status::Error, "mistral5: " + err};
    if (!pack_paired_downs(0, err)) return {model::Status::Error, "mistral5: " + err};
    prompt_peer_windows_ = !tier_->peers().empty() && !req.reproducible && !req.diag_tier_frozen &&
                           prompt_peer_resident(tier_->gpu_slots(), (int64_t) pack_.geo.n_expert * pack_.geo.n_moe,
                                                tier_->peer_homes(), pack_.geo.n_expert);
    // With homes on the card the base homes cannot be lent; elastic ext_ copy slots beside them shrink on demand
    // during PromptPath::begin(), so KV growth credits ext_ toward this soft prompt reserve target (and drops any
    // remaining soft headroom down to free_floor() before shrinking or refusing). Copies-only, a prompt borrows the
    // copies (PromptPath::begin) and the floor stays the tier's own. The staging counts every expert that
    // has no home on the card: a prompt drops the copies beside the homes first and stages their experts too.
    if (tier_->main_card_homes() == 0) prompt_reserve_bytes_ = 0;
    if (prompt_reserve_bytes_ > 0) {
        const int max_off = tier_->most_off_without_ext((int) pack_.experts.size());
        prompt_reserve_bytes_ += 2ull * (uint64_t) max_off * stage_slot_;
        basalt::log::info("basalt mistral5", "prompt reserve: %.0f MiB free above the VRAM reserve (%d expert%s a layer staged)",
                          (double) prompt_reserve_bytes_ / 1048576.0, max_off, max_off == 1 ? "" : "s");
    }
    if (dmap_[0]) {   // the head's rows are on the card now
        kernels::gather_rows(head_[0].w, (int64_t) mx8_bytes(1, head_[0].K), dmap_[0], dhead_[0].rows,
                             const_cast<uint8_t*>(dhead_[0].w), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's rows did not copy"};
    }
    if (head_screen_[0]) {   // the draft head is on the card now
        basalt::kernels::mx_screen_pack(draft_head().w, (int) pack_.geo.n_embd, draft_head().rows, head_screen_[0], nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's copy failed"};
    }
    if (vproxy_[0]) {
        const bool zeroed = cudaMemset(vhead_scr_, 0, basalt::kernels::mx_vhead_scratch_bytes()) == cudaSuccess;
        basalt::kernels::mx_vproxy_pack(head_[0].w, (int) pack_.geo.n_embd, head_[0].rows, vproxy_[0], nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess || !zeroed) return {model::Status::Error, "mistral5: the verify head's copy failed"};
    }
    if (!shared_init(err)) return {model::Status::Error, "mistral5: " + err};
    for (int i = 0; i < slots_; ++i) {
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "mistral5: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    if (!prompt_->start_routed(err)) return {model::Status::Error, "mistral5: " + err};
    return {};
}

uint64_t Mistral5Model::prompt_room() const {
    if (!prompt_) return 0;   // tensor mode: the pair's prompt path keeps no reserve of its own
    const uint64_t held = prompt_->held_bytes();
    return prompt_reserve_bytes_ > held ? prompt_reserve_bytes_ - held : 0;
}

void Mistral5Model::register_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    sessions_.push_back(s);
}

void Mistral5Model::unregister_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    s->clear_idle_kept();
    sessions_.erase(std::remove(sessions_.begin(), sessions_.end(), s), sessions_.end());
}

bool Mistral5Model::claim_idle_kv(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    if (!s->idle_kept()) return false;
    s->clear_idle_kept();
    return true;
}

uint64_t Mistral5Model::idle_kept_bytes(const Session* except, const Session* except2) const {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    uint64_t total = 0;
    for (const Session* s : sessions_) {
        if (s == except || s == except2) continue;
        total += s->idle_kept_pool_bytes();
    }
    return total;
}

bool Mistral5Model::reclaim_idle_kv(Session* except, uint64_t need_pool, uint64_t need_vram, uint64_t keep_free,
                                    bool count_reservoir) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    bool freed_any = false;
    const auto satisfied = [&] {
        if (need_pool == UINT64_MAX) return false;
        if (need_pool > 0) {
            const std::lock_guard<std::mutex> plk(kv_pool_[0].mu);
            if (kv_pool_[0].pool.free() < need_pool) return false;
        }
        if (need_vram > 0 || keep_free > 0) {
            size_t free_b = 0, total_b = 0;
            if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!idle_kv_vram_satisfied(need_vram, keep_free, (uint64_t) free_b, kv_pool_[0].reservoir.free_bytes(),
                                        count_reservoir))
                return false;
        }
        return true;
    };
    for (Session* s : sessions_) {
        if (s == except || !s->idle_kept()) continue;
        if (idle_kv_stop_for_reservoir_floor(count_reservoir, need_pool, need_vram, keep_free,
                                              kv_pool_[0].reservoir.active(), kv_pool_[0].reservoir.owned_pages(),
                                              kv_pool_[0].reservoir.floor_pages()))
            break;
        if (satisfied()) break;
        if (s->release_idle_kv_locked() > 0) freed_any = true;
    }
    return freed_any;
}

void Mistral5Model::tp_abort_all() {
    tp_gate_.abort();
    for (auto* p : {tp_dec_, tp_lat_, tp_mtp_, tp_pf_}) if (p[0].valid()) basalt::kernels::tp_sync_abort(p[0]);
}

bool Mistral5Model::tp_timed_out_any() const {
    for (const auto* p : {tp_dec_, tp_lat_, tp_mtp_, tp_pf_})
        if (p[0].valid() && (basalt::kernels::tp_sync_timed_out(p[0]) || basalt::kernels::tp_sync_timed_out(p[1]))) return true;
    return false;
}

bool Mistral5Model::tp_recover_all(int wait_ms, std::string& err) {
    tp_abort_all();
    bool ok = true;
    auto rec = [&](const char* name, basalt::kernels::TpSync pair[2]) {
        if (!pair[0].valid()) return;
        std::string e;
        if (!basalt::kernels::tp_sync_recover(pair, wait_ms, e)) {
            ok = false;
            if (!err.empty()) err += "; ";
            err += std::string(name) + ": " + e;
        }
    };
    rec("decode", tp_dec_);
    rec("latent", tp_lat_);
    rec("drafter", tp_mtp_);
    rec("prompt", tp_pf_);
    if (ok) tp_gate_.reset();
    return ok;
}

void Mistral5Model::tp_recover_or_exit(int wait_ms) {
    std::string e;
    if (tp_recover_all(wait_ms, e)) return;
    basalt::log::error("basalt tensor", "%s; exiting", e.c_str());
    basalt::platform::hard_exit(1);
}

}  // namespace basalt::models::mistral5
