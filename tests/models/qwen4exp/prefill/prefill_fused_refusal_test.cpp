// prefill_fused_refusal_test - a resolved expert with no place: the three GPU-grouped fused paths refuse it (the
// flat NVFP4, the fused int8 and the MXFP8 batches).  A stale residency entry - a
// slot at or past the cache's live count - resolves device_slot to null; the paths passed it into their blob
// tables unchecked, and the kernel read address 0 instead of ending the request.  Each path is driven to its blob
// table with the stale entry and no routing, so every expert takes the resident branch: the refusal is the exact
// words, returned before any launch.  The cache is checked first - the live slots resolve, the one past them does
// not.  A second check: each path takes the streamed entries of its step, which a loop adapter gives a layer more than
// one of.  The geometry is the active shape's, with a small expert count and layer range; the layout is loaded
// process-wide, because the fp4 and MXFP8 paths read their layer's row at construction.  The argument a3b takes the
// 2048-wide shape.  Exit 77 without a CUDA
// device.  The struct's name is the friend declaration prefill.hpp makes for it (the WeightTableFixture pattern).
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "models/qwen4exp/prefill/run.hpp"
#include "models/qwen4exp/prefill/experts.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
using basalt::core::ExpertCache;
using basalt::core::ModelGeometry;
using basalt::core::QsaState;
using basalt::core::SessionState;
using basalt::core::WeightTable;
using basalt::prefill::Prefill;

constexpr int64_t LAYERS = 2, NEXP = 16, LIVE = 4, CHUNK = 256;
constexpr int kNvfp4 = 40;

const char* const want = "prefill: a resident expert's slot is past the expert cache's live end";

// the pack's layout, process-wide: every layer NVFP4 with a tail, as prefill_layout_test's is
bool load_layout(int embd, int ff, std::string& err) {
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < LAYERS; ++l) {
        cpu::NativeFmt f;
        if (!cpu::native_fmt(kNvfp4, kNvfp4, embd, ff, f, err)) return false;
        t << l << ' ' << kNvfp4 << ' ' << kNvfp4 << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * NEXP;
    }
    return cpu::expert_layout_load_text(t.str(), LAYERS, NEXP, err, embd, ff);
}
}  // namespace

// in the befriending class's namespace, as the WeightTableFixture pattern does
namespace basalt::prefill {

struct PrefillFusedRefusalTest {
    static int run() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
            std::printf("no CUDA device: skipped\n");
            return 77;
        }
        std::string err;
        const auto s = basalt::models::qwen4exp::active_shape();
        if (!load_layout(s.embd, s.ff, err)) {
            std::printf("FAIL: layout: %s\n", err.c_str());
            return 1;
        }
        // the geometry at the active shape's constants, with a small expert count and layer range
        ModelGeometry g;
        g.n_embd = s.embd;
        g.n_head = s.heads;
        g.ssm_v_heads = s.gdn_v;
        g.idx_key_dim = s.idx_dim;
        g.hc_lr = s.lr;
        g.n_ff = s.ff;
        g.n_layers = LAYERS;
        g.n_expert = NEXP;
        // the session: k is the geometry's, and one QSA state - init reads the primary's kv_mode (0: every page in VRAM)
        SessionState ss;
        ss.k = g.n_expert_used;
        QsaState qsa{};
        ss.qsa_states = &qsa;
        // the cache: LIVE slots, all of them live; the stale entry is the one past them
        ExpertCache cache;
        const int64_t blob = (int64_t) cpu::expert_layout().max_blob;
        if (!cache.open(LIVE, LAYERS, NEXP, blob, err)) {
            std::printf("FAIL: cache: %s\n", err.c_str());
            return 1;
        }
        if (cache.device_slot((int32_t) (LIVE - 1)) == nullptr || cache.device_slot((int32_t) LIVE) != nullptr) {
            std::printf("FAIL: the live slots do not resolve, or the one past them does\n");
            return 1;
        }
        // the stale residency: every entry a slot past the live count
        std::vector<int32_t> host_res((size_t) LAYERS * NEXP, (int32_t) LIVE);
        cudaStream_t cs = nullptr;
        if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) {
            std::printf("FAIL: the stream\n");
            return 1;
        }
        WeightTable wt;
        int bad = 0;
        {
            Prefill p;
            if (!p.init(wt, g, ss, nullptr, &cache, host_res.data(), CHUNK, (void*) cs, err, nullptr, 0)) {
                std::printf("FAIL: init: %s\n", err.c_str());
                bad = 1;
            } else {
                // no routing: every expert takes the resident branch, and the stale entry is what each path resolves
                std::vector<int64_t> tokens((size_t) CHUNK, 0);
                Prefill::Run r(p, tokens.data(), CHUNK, 0, err);
                Prefill::Run::Chunk ch(r, 0);
                ch.seq_start.assign((size_t) LAYERS + 1, 0);
                Prefill::Run::Chunk::Experts e(ch, 0);
                struct Path {
                    const char* name;
                    bool (*call)(Prefill::Run::Chunk::Experts&);
                };
                const Path paths[] = {
                    {"fused int8", [](Prefill::Run::Chunk::Experts& x) { return x.fused(); }},
                    {"flat NVFP4", [](Prefill::Run::Chunk::Experts& x) { return x.fp4_fused(); }},
                    {"MXFP8", [](Prefill::Run::Chunk::Experts& x) { return x.mx8_flat(); }},
                };
                for (const Path& path : paths) {
                    err.clear();
                    const bool got = path.call(e);
                    if (got || err != want) {
                        std::printf("FAIL: %s: %s\n", path.name, got ? "accepted the stale slot" : err.c_str());
                        bad = 1;
                    }
                }
                // step 1 runs layer 0 again: its streamed entry is expert 0, which has no slot, and step 0's is another.
                // Taken from the step the walk reaches expert 1's stale slot, taken from the layer it stops at expert 0.
                host_res[0] = -1;
                ch.seq = {{0, (int32_t) NEXP - 1, nullptr, -1, nullptr}, {0, 0, nullptr, -1, nullptr}};
                ch.seq_start = {0, 1, 2};
                ch.cur_step = 1;
                for (const Path& path : paths) {
                    err.clear();
                    if (path.call(e) || err != want) {
                        std::printf("FAIL: %s, second step of a layer: %s\n", path.name, err.empty() ? "accepted the stale slot" : err.c_str());
                        bad = 1;
                    }
                }
                ch.seq.clear();
            }
        }   // the destructor frees what init made
        cudaStreamDestroy(cs);
        if (bad) return 1;
        std::printf("ok - the three fused paths refuse a stale slot and take their step's entries\n");
        return 0;
    }
};

}  // namespace basalt::prefill

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "a3b")
        basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
    return basalt::prefill::PrefillFusedRefusalTest::run();
}