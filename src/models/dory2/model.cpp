// src/models/dory2/model.cpp - Dory 2.0 on one card: plan() sizes and allocates the pack's weights, the loop table and the
// session's caches; attach() fills the loop table and softplus(state_alpha) and starts the session.
#include "models/dory2/model.hpp"

#include "models/dory2/session.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/dory2/kernels/expand.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::dory2 {

namespace {

constexpr uint64_t kRuntimeMarginMib = 256;   // left free for what the CUDA runtime and the sampler allocate later
constexpr uint64_t kOutputAlign = 256;        // SessionBytes::output rounds up to this
constexpr uint64_t kGraphLayerBytes = 64 << 10;   // a batch graph's device memory a sublayer, rounded up

uint64_t mib(uint64_t n) { return n << 20; }

uint64_t round_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

void free_block(void* p) {
    if (!p) return;
    const cudaError_t e = cudaFree(p);
    if (e != cudaSuccess) basalt::log::info("basalt dory2", "cudaFree: %s", cudaGetErrorString(e));
}

// Allocates `bytes` on the card (zeroed when `zero`) and records the block in `blocks`.
bool alloc_device(std::vector<void*>& blocks, uint64_t bytes, bool zero, void*& out, std::string& err) {
    out = nullptr;
    if (bytes == 0) return true;
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        err = "dory2: cannot allocate " + std::to_string(bytes) + " bytes on the card: " + cudaGetErrorString(e);
        return false;
    }
    blocks.push_back(p);
    out = p;
    if (zero) {
        e = cudaMemset(p, 0, bytes);
        if (e != cudaSuccess) {
            err = std::string("dory2: cannot zero a card block: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

// How a device matrix is held: NVFP4 as planes when rows % 128 == 0 and K % 256 == 0, else as BF16; MXFP8 as planes when
// K % 256 == 0, else as BF16; the rest as they are. Shapes are GGUF order: K first, then the rows.
int held_type(const TensorRef& t) {
    if (t.shape.size() != 2) return t.type;
    if (t.type == kTypeNvfp4) return t.shape[1] % 128 == 0 && t.shape[0] % 256 == 0 ? kTypeNvfp4Planes : kTypeBf16;
    if (t.type == kTypeMxfp8) return t.shape[0] % 256 == 0 ? kTypeMxfp8Planes : kTypeBf16;
    return t.type;
}

// The buffer's bytes: the pack's blocks, or BF16 rows of K values.
uint64_t held_bytes(const TensorRef& t) {
    if (held_type(t) == kTypeMxfp8Planes) return t.shape[0] * t.shape[1] / 32 * 34;
    if (held_type(t) == kTypeBf16 && t.type != kTypeBf16) return t.shape[0] * t.shape[1] * 2;
    return t.bytes;
}

// Converts a device matrix from its pack layout to held_type. Planes are made in the scratch from the blocks in place,
// then copied back. BF16 rows are expanded a chunk at a time: the blocks sit at the buffer's tail, and chunks front to
// back never overwrite an unread block (2K r <= tail + r * bytes_per_row for every r).
bool hold_matrix(Matrix& m, const TensorRef& t, const std::string& name, void* scratch, uint64_t scratch_bytes,
                 int32_t* inexact, std::string& err) {
    const int64_t K = (int64_t) t.shape[0], rows = (int64_t) t.shape[1];
    char* front = static_cast<char*>(const_cast<void*>(m.w));
    auto fail = [&](const std::string& what) {
        err = "dory2: " + name + ": " + what;
        return false;
    };
    if (m.type == kTypeMxfp8Planes) {   // the blocks at the tail are staged whole, then the planes are written over them
        const uint64_t blocks = t.bytes;
        if (blocks > scratch_bytes) return fail("the scratch is too small");
        if (cudaMemcpy(scratch, front + held_bytes(t) - blocks, blocks, cudaMemcpyDeviceToDevice) != cudaSuccess)
            return fail("cannot stage the blocks");
        if (cudaMemset(inexact, 0, sizeof(int32_t)) != cudaSuccess) return fail("cannot clear the check");
        basalt::kernels::wgemm::mxfp8_planes(scratch, rows, K, front, inexact, nullptr);
        int32_t bad = 0;
        if (cudaMemcpy(&bad, inexact, sizeof bad, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("cannot read the check");
        if (bad != 0) return fail(std::to_string(bad) + " values may leave the BF16 range");
        return cudaDeviceSynchronize() == cudaSuccess ? true : fail("the planes conversion failed");
    }
    if (m.type == kTypeNvfp4Planes) {
        basalt::kernels::nvfp4p::from_blocks(front, rows, K, scratch, nullptr);
        if (cudaMemcpy(front, scratch, t.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) return fail("cannot copy the planes");
        return cudaDeviceSynchronize() == cudaSuccess ? true : fail("the planes conversion failed");
    }
    const uint64_t bpr = rows > 0 ? t.bytes / (uint64_t) rows : 0;
    if (bpr == 0 || bpr * (uint64_t) rows != t.bytes) return fail("the blocks do not hold whole rows");
    const uint64_t tail = (uint64_t) rows * (uint64_t) K * 2 - t.bytes;
    const int64_t per = (int64_t) (scratch_bytes / bpr);
    if (per < 1) return fail("the scratch is too small");
    for (int64_t r0 = 0; r0 < rows; r0 += per) {
        const int64_t n = std::min(per, rows - r0);
        if (cudaMemcpy(scratch, front + tail + (uint64_t) r0 * bpr, (size_t) n * bpr, cudaMemcpyDeviceToDevice) != cudaSuccess)
            return fail("cannot stage the blocks");
        if (cudaMemset(inexact, 0, sizeof(int32_t)) != cudaSuccess) return fail("cannot clear the check");
        if (!expand_bf16(t.type, scratch, n, K, reinterpret_cast<uint16_t*>(front + r0 * K * 2), inexact, nullptr))
            return fail("the expansion refused the shape");
        int32_t bad = 0;
        if (cudaMemcpy(&bad, inexact, sizeof bad, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("cannot read the check");
        if (bad != 0) return fail(std::to_string(bad) + " values do not fit BF16 exactly");
    }
    return true;
}

// The tensors the loop conditioning reads on the host; attach builds the table from them and drops them.
bool host_only(const std::string& n) {
    if (n == "state_alpha") return true;
    if (n.size() > 6 && n.compare(n.size() - 6, 6, ".scale") == 0) return true;
    if (n.rfind("cond_mlp_", 0) == 0) return true;
    for (const char* p : {"loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix"})
        if (n.rfind(p, 0) == 0) return true;
    return n.find(".cond_") != std::string::npos;
}

// log(1 + exp(x)) without overflow.
double softplus(double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

// The bytes of one cache (K or V) of a session at `context`.
uint64_t kv_half_bytes(const Geometry& g, int loops, int64_t context) {
    return (uint64_t) state_size(g, loops).attn * (uint64_t) context * (uint64_t) g.n_kv_head * (uint64_t) g.head_dim *
           sizeof(uint16_t);
}

// The conversion scratch: the largest NVFP4 or MXFP8 tensor of the pack, and at least 32 MiB.
uint64_t conversion_scratch_bytes(const Pack& pack) {
    uint64_t bytes = mib(32);
    for (const auto& [name, t] : pack.tensors)
        if (t.type == kTypeNvfp4 || t.type == kTypeMxfp8) bytes = std::max<uint64_t>(bytes, t.bytes);
    return bytes;
}

}  // namespace

int& loops_flag() {
    static int v = 0;
    return v;
}

int& loop_draft_flag() {
    static int v = 0;
    return v;
}

bool& gdp_bf16_flag() {
    static bool v = false;
    return v;
}

// A chat's log of deferred GDP updates (Cache::log).
static uint64_t log_bytes(const Geometry& g, const StateSize& st) { return (uint64_t) st.gdp * (uint64_t) gdp_shape(g).log_floats() * sizeof(float); }

SessionBytes session_bytes(const Geometry& g, int loops, int64_t context, uint64_t conversion_scratch, bool draft,
                           int sessions) {
    SessionBytes b;
    const StateSize st = state_size(g, loops);
    const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(kMaxRows, context));
    b.kv = st.position_bytes() * (uint64_t) context;
    b.sessions = sessions;
    b.running = st.running_bytes() + (sessions > 1 ? log_bytes(g, st) : 0);
    if (draft) b.chain = st.running_bytes();
    b.scratch = Forward::scratch_bytes(g, rows, context, sessions > 1 ? kBatchRows : kWindowRows);
    if (kv_half_bytes(g, loops, context) < conversion_scratch) b.conversion = conversion_scratch;
    const uint64_t logits = round_up((uint64_t) g.n_vocab * sizeof(float), kOutputAlign);   // one row's
    b.output = (kWindowRows + 2) * logits + round_up(((uint64_t) g.n_vocab + 31) / 32 * 4, kOutputAlign) + kOutputAlign;
    if (sessions > 1) {
        b.batch = kBatchRows * logits + kOutputAlign;
        // the batch windows' captured graphs, by the sublayers a pass runs
        b.batch += (uint64_t) model::BatchShared::graph_cap(sessions) * (uint64_t) (g.n_in + g.n_rec * loops + g.n_out) * kGraphLayerBytes;
    }
    if (draft) b.output += logits + kOutputAlign;   // the draft logits' row, and the draft pick and its probability
    b.output += round_up(logprobs_floats(g.n_vocab) * sizeof(float), kOutputAlign);   // row_logprobs' buffer
    return b;
}

int64_t fitting_context(const Geometry& g, int loops, int64_t most, uint64_t room, uint64_t conversion_scratch, bool draft,
                        int sessions) {
    const auto longest = [&](int64_t hi, uint64_t scratch) -> int64_t {
        const auto fits = [&](int64_t c) { return session_bytes(g, loops, c, scratch, draft, sessions).total() <= room; };
        if (hi < 1 || !fits(1)) return 0;
        int64_t lo = 1;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo + 1) / 2;
            if (fits(mid)) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };
    // The conversion scratch is charged below a certain context only, so the total grows with the context on each side of it.
    const int64_t c = longest(most, 0);
    if (c < 1 || session_bytes(g, loops, c, conversion_scratch, draft, sessions).total() <= room) return c;
    return longest(c, conversion_scratch);
}

Dory2Model::~Dory2Model() {
    batch_.graphs.clear();
    forward_.reset();
    if (stream_) cudaStreamDestroy(stream_);
    if (batch_picks_h_) cudaFreeHost(batch_picks_h_);
    for (void* p : device_blocks_) free_block(p);
    device_blocks_.clear();
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

model::Result Dory2Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                               std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "dory2: no model path"};
    if (req.gpus.cards.size() > 1)
        return {model::Status::Refused, "dory2: runs on one card; " + std::to_string(req.gpus.cards.size()) + " given"};
    const int n_sessions = std::max(1, req.sessions);
    if (n_sessions > kMaxSessions)
        return {model::Status::Refused, "dory2: at most " + std::to_string(kMaxSessions) + " sessions; " +
                                            std::to_string(req.sessions) + " asked"};

    std::string err;
    if (!open_pack(req.paths[0], pack_, err)) return {model::Status::Error, "dory2: " + err};
    pack_.geo.gdp_bf16 = gdp_bf16_flag();   // the sizes and the kernels follow it
    const Geometry& g = pack_.geo;

    desc_ = model::ModelDesc{};
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = 0;
    desc_.n_expert_used = 0;
    desc_.n_ff_exp = 0;
    desc_.n_expert_shared = 0;
    desc_.context_length = g.context;

    const int loops = loops_flag() != 0 ? loops_flag() : g.default_loops;
    if (loops < 1 || loops > g.default_loops)
        return {model::Status::Refused, "dory2: --loops " + std::to_string(loops) + ", the model runs 1.." +
                                            std::to_string(g.default_loops)};
    const int64_t most = req.max_context > 0 ? std::min<int64_t>(req.max_context, g.context) : g.context;
    const int draft_req = loop_draft_flag();
    if (draft_req > 7)
        return {model::Status::Refused,
                "dory2: --loop-draft " + std::to_string(draft_req) + ", the drafter takes 1 to 7 (0 = off)"};
    const bool drafting = draft_req > 0 && loops > 1;
    if (draft_req > 0 && !drafting)
        basalt::log::info("basalt dory2", "--loop-draft %d: the model runs 1 loop, drafting is off", draft_req);
    loop_draft_ = drafting ? draft_req : 0;

    read_fd_ = platform::open_fd_utf8(req.paths[0]);
    if (read_fd_ < 0) return {model::Status::Error, "dory2: cannot open " + req.paths[0]};
    if (cudaGetDevice(&device_) != cudaSuccess) return {model::Status::Error, "dory2: cudaGetDevice failed"};
    basalt::kernels::wgemm::plan_device(device_);

    // Device weights, and the host copies of the conditioning tensors. A held matrix's buffer may be larger than its
    // blocks: the blocks are read to its tail (attach converts them).
    const int fid = reads.file_fd(read_fd_);
    std::map<std::string, void*> dev;
    uint64_t weight_bytes = 0;
    for (const auto& [name, t] : pack_.tensors) {
        core::LoadItem it;
        it.file = fid;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.conv = core::Conv::Copy;
        if (host_only(name)) {
            std::vector<uint8_t>& buf = host_[name];
            buf.resize(t.bytes);
            it.host = buf.data();
        } else {
            const uint64_t size = held_bytes(t);
            void* p = nullptr;
            if (!alloc_device(device_blocks_, size, false, p, err)) return {model::Status::Error, err};
            it.dev = static_cast<char*>(p) + (size - t.bytes);
            it.device = device_;
            dev[name] = p;
            weight_bytes += size;
        }
        reads.add(it);
    }

    std::string missing;
    auto ptr = [&](const std::string& n) -> void* {
        auto it = dev.find(n);
        if (it == dev.end()) {
            if (missing.empty()) missing = n;
            return nullptr;
        }
        return it->second;
    };
    auto u16 = [&](const std::string& n) { return static_cast<const uint16_t*>(ptr(n)); };
    auto f32 = [&](const std::string& n) { return static_cast<const float*>(ptr(n)); };

    auto mat = [&](const std::string& n) {
        Matrix m;
        m.w = ptr(n);
        if (const TensorRef* t = pack_.find(n)) m.type = held_type(*t);
        return m;
    };
    weights_.embd = u16("token_embd.weight");
    weights_.head = mat("output.weight");
    weights_.out_norm = f32("output_norm.weight");
    weights_.entry_norm = f32("loop_entry_norm.weight");
    weights_.state_update = mat("state_update.weight");
    weights_.state_update_bias = f32("state_update.bias");
    weights_.layers.assign((size_t) g.n_layers(), LayerWeights{});
    for (int p = 0; p < g.n_layers(); ++p) {
        LayerWeights& L = weights_.layers[(size_t) p];
        const std::string pre = "blk." + std::to_string(p) + ".";
        L.kind = g.kinds[(size_t) p];
        L.norm = f32(pre + "norm.weight");
        switch (L.kind) {
            case Kind::Gdp:
                L.q = mat(pre + "gdp_q.weight");
                L.k = mat(pre + "gdp_k.weight");
                L.v = mat(pre + "gdp_v.weight");
                L.out = mat(pre + "gdp_out.weight");
                L.z = mat(pre + "gdp_z.weight");
                L.a = mat(pre + "gdp_a.weight");
                L.b = mat(pre + "gdp_b.weight");
                L.conv = f32(pre + "gdp_conv.weight");
                L.a_log = f32(pre + "gdp_a_log");
                L.dt = f32(pre + "gdp_dt");
                L.gdp_norm = f32(pre + "gdp_norm.weight");
                break;
            case Kind::Attention:
                L.q = mat(pre + "attn_q.weight");
                L.k = mat(pre + "attn_k.weight");
                L.v = mat(pre + "attn_v.weight");
                L.out = mat(pre + "attn_output.weight");
                break;
            case Kind::Mlp:
                L.up = mat(pre + "ffn_up.weight");
                L.down = mat(pre + "ffn_down.weight");
                break;
        }
        if (p >= g.n_in) {
            L.adapter_up = mat(pre + "adapter_up.weight");
            L.adapter_down = mat(pre + "adapter_down.weight");
        }
    }
    if (!missing.empty()) return {model::Status::Error, "dory2: tensor " + missing + " is not in the pack"};

    // The loop table (rows for n = 1..default_loops) and softplus(state_alpha), filled by attach.
    const LoopShape shape = loop_shape(g);
    const uint64_t table_bytes = shape.table_floats(g.default_loops) * sizeof(float);
    const uint64_t alpha_bytes = (uint64_t) g.n_embd * sizeof(float);
    void *table = nullptr, *alpha = nullptr;
    if (!alloc_device(device_blocks_, table_bytes, false, table, err)) return {model::Status::Error, err};
    if (!alloc_device(device_blocks_, alpha_bytes, false, alpha, err)) return {model::Status::Error, err};
    weights_.loop_table = static_cast<const float*>(table);
    weights_.alpha = static_cast<const float*>(alpha);

    // What the caches and the scratch may take: the free memory less the reserve and the runtime's margin.
    uint64_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return {model::Status::Error, "dory2: cudaMemGetInfo failed"};
    const uint64_t reserve = mib(req.vram_reserve_mib > 0 ? (uint64_t) req.vram_reserve_mib : 0);
    const uint64_t margin = mib(kRuntimeMarginMib);
    const uint64_t room = free_bytes > reserve + margin ? free_bytes - reserve - margin : 0;

    const uint64_t scratch = conversion_scratch_bytes(pack_);
    const uint64_t need = session_bytes(g, loops, most, scratch, drafting, n_sessions).total();
    if (need > room) {
        const int64_t longest = fitting_context(g, loops, most, room, scratch, drafting, n_sessions);
        int fewer = 0;
        for (int l = loops - 1; l >= 1 && fewer == 0; --l)
            if (session_bytes(g, l, most, scratch, drafting && l > 1, n_sessions).total() <= room) fewer = l;
        std::string msg = "dory2: " + (n_sessions > 1 ? std::to_string(n_sessions) + " sessions of " : std::string()) + std::to_string(loops) +
                          " loops at context " + std::to_string(most) + " need " +
                          std::to_string(need >> 20) + " MiB, " + std::to_string(room >> 20) +
                          " MiB are free for the session; the longest context that fits is " + std::to_string(longest) +
                          " (a smaller --max-context)";
        msg += fewer != 0 ? ", or fewer loops (--loops " + std::to_string(fewer) + " fits at this context)."
                          : "; fewer loops do not fit at this context.";
        return {model::Status::Refused, msg};
    }

    // The caches, zeroed: K and V are half of each position's bytes, the GDP states the running state.
    const StateSize st = state_size(g, loops);
    const uint64_t kv_half = kv_half_bytes(g, loops, most);
    caches_.assign((size_t) n_sessions, Cache{});
    for (Cache& c : caches_) {
        void *gdp = nullptr, *k = nullptr, *v = nullptr;
        if (!alloc_device(device_blocks_, st.running_bytes(), true, gdp, err)) return {model::Status::Error, err};
        if (!alloc_device(device_blocks_, kv_half, true, k, err)) return {model::Status::Error, err};
        if (!alloc_device(device_blocks_, kv_half, true, v, err)) return {model::Status::Error, err};
        if (n_sessions > 1) {
            void* log = nullptr;
            if (!alloc_device(device_blocks_, log_bytes(g, st), true, log, err)) return {model::Status::Error, err};
            c.log = static_cast<float*>(log);
        }
        c.gdp = static_cast<float*>(gdp);
        c.k = static_cast<uint16_t*>(k);
        c.v = static_cast<uint16_t*>(v);
        c.context = most;
        c.loops = loops;
    }
    if (n_sessions > 1) {
        void *l = nullptr, *p = nullptr;
        if (!alloc_device(device_blocks_, (uint64_t) kBatchRows * g.n_vocab * sizeof(float), false, l, err) ||
            !alloc_device(device_blocks_, kBatchRows * sizeof(int32_t), false, p, err))
            return {model::Status::Error, err};
        batch_logits_ = static_cast<float*>(l);
        batch_picks_ = static_cast<int32_t*>(p);
        if (cudaMallocHost((void**) &batch_picks_h_, kBatchRows * sizeof(int32_t)) != cudaSuccess)
            return {model::Status::Error, "dory2: out of pinned memory for the batch's picks"};
    }
    context_ = most;
    if (drafting) {
        void* cg = nullptr;
        if (!alloc_device(device_blocks_, st.running_bytes(), true, cg, err)) return {model::Status::Error, err};
        chain_gdp_ = static_cast<float*>(cg);
    }

    forward_ = std::make_unique<Forward>(g, weights_);
    if (!forward_->allocate((int) std::max<int64_t>(1, std::min<int64_t>(kMaxRows, most)), most, err,
                            n_sessions > 1 ? kBatchRows : kWindowRows))
        return {model::Status::Error, "dory2: " + err};

    const uint64_t cache_bytes = (uint64_t) n_sessions * (st.running_bytes() + 2 * kv_half) + (drafting ? st.running_bytes() : 0);
    const uint64_t all_weights = weight_bytes + table_bytes + alpha_bytes;
    basalt::log::info("basalt dory2", "%d loops, context %llu, %.1f KiB a token, %.0f MiB of weights, %.0f MiB of caches",
                      loops, (unsigned long long) most, (double) st.position_bytes() / 1024.0,
                      (double) all_weights / (double) mib(1), (double) cache_bytes / (double) mib(1));
    if (drafting)
        basalt::log::info("basalt dory2", "loop-draft %d: drafts at 1 loop on the model's own cache, %.1f MiB more", loop_draft_,
                          (double) st.running_bytes() / (double) mib(1));
    return {};
}

void Dory2Model::batch_failed() {
    for (const Lane& a : batch_lanes_) open_[(size_t) (a.c - caches_.data())]->drop_state();
}

model::Result Dory2Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const Geometry& g = pack_.geo;
    std::string err;

    // A matrix's scale is the F32 tensor X.scale, read to host_ at load; the host matrices bind here, the device ones below.
    std::string scale_missing;
    auto bind = [&](Matrix& m, const std::string& base) {
        if (!m) return;
        auto s = host_.find(base + ".scale");
        if (s == host_.end()) {
            if (m.type == kTypeNvfp4 && scale_missing.empty()) scale_missing = base;
            return;
        }
        m.scale = *reinterpret_cast<const float*>(s->second.data());
    };

    std::string missing;
    auto hw = [&](const std::string& n, int in, int out) -> Head {
        Head h;
        h.in = in;
        h.out = out;
        auto w = host_.find(n + ".weight");
        auto b = host_.find(n + ".bias");
        if (w == host_.end() || b == host_.end()) {
            if (missing.empty()) missing = n;
            return h;
        }
        h.w.w = w->second.data();
        if (const TensorRef* t = pack_.find(n + ".weight")) h.w.type = t->type;
        bind(h.w, n);
        h.b = reinterpret_cast<const float*>(b->second.data());
        return h;
    };

    const int C = g.cond_dim, D = g.n_embd, R = g.adapter_rank;
    LoopWeights lw;
    lw.mlp0 = hw("cond_mlp_0", 2 * C, C);
    lw.mlp2 = hw("cond_mlp_2", C, C);
    for (int j = 0; j < g.n_cond(); ++j) {
        const std::string pre = "blk." + std::to_string(g.n_in + j) + ".";
        CondHeads ch;
        ch.gamma = hw(pre + "cond_gamma", C, D);
        ch.beta = hw(pre + "cond_beta", C, D);
        ch.gate = hw(pre + "cond_gate", C, D);
        ch.adapter_gate = hw(pre + "cond_adapter_gate", C, R);
        lw.layers.push_back(ch);
    }
    lw.entry_gamma = hw("loop_entry_gamma", C, D);
    lw.entry_beta = hw("loop_entry_beta", C, D);
    lw.input_mix = hw("loop_input_mix", C, D);
    lw.exit_gate = hw("loop_exit_gate", C, D);
    if (!missing.empty()) return {model::Status::Error, "dory2: conditioning tensor " + missing + " is not loaded"};

    // The device matrices: scales (the ones not 1 in one block), then each held as planes or BF16 (hold_matrix).
    std::vector<std::pair<Matrix*, std::string>> dev;   // the matrix and its tensor name without ".weight"
    dev.push_back({&weights_.head, "output"});
    dev.push_back({&weights_.state_update, "state_update"});
    for (int p = 0; p < g.n_layers(); ++p) {
        LayerWeights& L = weights_.layers[(size_t) p];
        const std::string pre = "blk." + std::to_string(p) + ".";
        switch (L.kind) {
            case Kind::Gdp:
                dev.push_back({&L.q, pre + "gdp_q"});
                dev.push_back({&L.k, pre + "gdp_k"});
                dev.push_back({&L.v, pre + "gdp_v"});
                dev.push_back({&L.out, pre + "gdp_out"});
                dev.push_back({&L.z, pre + "gdp_z"});
                dev.push_back({&L.a, pre + "gdp_a"});
                dev.push_back({&L.b, pre + "gdp_b"});
                break;
            case Kind::Attention:
                dev.push_back({&L.q, pre + "attn_q"});
                dev.push_back({&L.k, pre + "attn_k"});
                dev.push_back({&L.v, pre + "attn_v"});
                dev.push_back({&L.out, pre + "attn_output"});
                break;
            case Kind::Mlp:
                dev.push_back({&L.up, pre + "ffn_up"});
                dev.push_back({&L.down, pre + "ffn_down"});
                break;
        }
        dev.push_back({&L.adapter_up, pre + "adapter_up"});
        dev.push_back({&L.adapter_down, pre + "adapter_down"});
    }
    std::vector<std::pair<Matrix*, float>> scaled;
    for (auto& [m, base] : dev) {
        if (!*m) continue;
        const TensorRef* t = pack_.find(base + ".weight");
        if (!t) return {model::Status::Error, "dory2: tensor " + base + ".weight is not in the pack"};
        auto s = host_.find(base + ".scale");
        if (s == host_.end()) {
            if (t->type == kTypeNvfp4) return {model::Status::Error, "dory2: matrix scale " + base + ".scale is not loaded"};
            continue;
        }
        m->scale = *reinterpret_cast<const float*>(s->second.data());
        if (m->scale != 1.0f) scaled.push_back({m, m->scale});
    }
    if (!scaled.empty()) {
        void* block = nullptr;
        if (!alloc_device(device_blocks_, scaled.size() * sizeof(float), false, block, err))
            return {model::Status::Error, err};
        std::vector<float> values;
        for (size_t i = 0; i < scaled.size(); ++i) {
            scaled[i].first->scale_dev = static_cast<float*>(block) + i;
            values.push_back(scaled[i].second);
        }
        if (cudaMemcpy(block, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return {model::Status::Error, "dory2: cannot upload the matrix scales"};
    }
    {
        // The conversion scratch is the caches' K block when that is big enough; it is zeroed again after the conversions.
        const uint64_t scratch_size = conversion_scratch_bytes(pack_);
        const uint64_t kv_half = kv_half_bytes(g, caches_[0].loops, caches_[0].context);
        const bool reuse = kv_half >= scratch_size;
        void* sp = nullptr;
        void* ip = nullptr;
        if (!reuse && cudaMalloc(&sp, scratch_size) != cudaSuccess)
            return {model::Status::Error, "dory2: cannot allocate the conversion scratch"};
        std::unique_ptr<void, void (*)(void*)> own_scratch(sp, free_block);
        if (cudaMalloc(&ip, sizeof(int32_t)) != cudaSuccess)
            return {model::Status::Error, "dory2: cannot allocate the conversion scratch"};
        std::unique_ptr<void, void (*)(void*)> inexact(ip, free_block);
        void* scratch = reuse ? static_cast<void*>(caches_[0].k) : sp;
        for (auto& [m, base] : dev) {
            if (!*m) continue;
            const std::string name = base + ".weight";
            const TensorRef* t = pack_.find(name);
            if (m->type == t->type) continue;
            if (!hold_matrix(*m, *t, name, scratch, scratch_size, static_cast<int32_t*>(ip), err))
                return {model::Status::Error, err};
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "dory2: the conversions failed"};
        if (reuse && cudaMemset(caches_[0].k, 0, kv_half) != cudaSuccess)
            return {model::Status::Error, "dory2: cannot clear the cache"};
    }

    const LoopShape shape = loop_shape(g);
    if (const std::string bad = check_loop_weights(shape, lw); !bad.empty()) return {model::Status::Error, "dory2: " + bad};

    const size_t table_n = shape.table_floats(g.default_loops);
    std::vector<float> table(table_n);
    if (!build_loop_table(shape, lw, table.data(), err)) return {model::Status::Error, "dory2: " + err};
    if (cudaMemcpy(const_cast<float*>(weights_.loop_table), table.data(), table_n * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess)
        return {model::Status::Error, "dory2: cannot upload the loop table"};

    auto sa = host_.find("state_alpha");
    if (sa == host_.end()) return {model::Status::Error, "dory2: state_alpha is not loaded"};
    const float* raw = reinterpret_cast<const float*>(sa->second.data());
    std::vector<float> alpha((size_t) g.n_embd);
    for (size_t i = 0; i < alpha.size(); ++i) alpha[i] = (float) softplus((double) raw[i]);
    if (cudaMemcpy(const_cast<float*>(weights_.alpha), alpha.data(), alpha.size() * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess)
        return {model::Status::Error, "dory2: cannot upload alpha"};

    if (!scale_missing.empty()) return {model::Status::Error, "dory2: matrix scale " + scale_missing + ".scale is not loaded"};

    host_.clear();

    if (cudaStreamCreate(&stream_) != cudaSuccess) return {model::Status::Error, "dory2: cannot create a stream"};
    batch_.set_slots(this->sessions());
    for (int i = 0; i < this->sessions(); ++i) {
        auto session = std::make_unique<Dory2Session>(*this, i);
        if (model::Result r = session->open(); !r.ok()) return r;
        open_.push_back(session.get());
        sessions.push_back(std::move(session));
    }
    return {};
}

}  // namespace basalt::models::dory2
