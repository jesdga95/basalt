// tests/models/qwen4exp/cvec_identity_test.cpp - disk cache identity from loaded control-vector buffers.
// Covers startup file replacement between load and ConversationStore initialization, scale-only changes,
// mode/layer-range changes, multi-file sums, -0.0f normalization, and invalid buffer rejection.

#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/cli/control_vectors.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using basalt::core::ConversationBuffer;
using basalt::core::ConversationCheckpoint;
using basalt::core::ConversationKv;
using basalt::core::ConversationStore;
using basalt::core::SavedConversation;
using basalt::models::qwen4exp::Options;
using basalt::models::qwen4exp::cli::PreparedControlVectors;
using basalt::models::qwen4exp::cli::prepare_control_vectors;

namespace {

int g_fail = 0;
#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((v >> (i * 8)) & 0xff));
}
void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t) ((v >> (i * 8)) & 0xff));
}
void append_str(std::vector<uint8_t>& out, const std::string& s) {
    append_u64(out, (uint64_t) s.size());
    out.insert(out.end(), s.begin(), s.end());
}

// Write a minimal valid GGUF v3 controlvector file with direction.1 and direction.2 f32 tensors.
void write_cvec_gguf(const fs::path& path, const std::vector<float>& d1, const std::vector<float>& d2) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3);   // GGUF v3
    append_u64(buf, 2);   // 2 tensors
    append_u64(buf, 1);   // 1 metadata KV
    // KV: general.architecture = "controlvector" (type 8 = string)
    append_str(buf, "general.architecture");
    append_u32(buf, 8);
    append_str(buf, "controlvector");
    // Tensor 0: direction.1 (f32, type 0)
    const uint64_t b1 = (uint64_t) d1.size() * sizeof(float);
    const uint64_t off2 = (b1 + 31ull) & ~31ull;
    append_str(buf, "direction.1");
    append_u32(buf, 1);
    append_u64(buf, (uint64_t) d1.size());
    append_u32(buf, 0);
    append_u64(buf, 0);
    // Tensor 1: direction.2 (f32, type 0)
    append_str(buf, "direction.2");
    append_u32(buf, 1);
    append_u64(buf, (uint64_t) d2.size());
    append_u32(buf, 0);
    append_u64(buf, off2);
    // Align data section to 32 bytes
    while (buf.size() % 32 != 0) buf.push_back(0);
    const size_t data_start = buf.size();
    const uint8_t* p1 = reinterpret_cast<const uint8_t*>(d1.data());
    buf.insert(buf.end(), p1, p1 + b1);
    while (buf.size() - data_start < off2) buf.push_back(0);
    const uint8_t* p2 = reinterpret_cast<const uint8_t*>(d2.data());
    buf.insert(buf.end(), p2, p2 + d2.size() * sizeof(float));

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size());
    CHECK(f.good());
}

SavedConversation make_conversation(const std::vector<int32_t>& ids) {
    auto fill_buf = [](ConversationBuffer& b, size_t n, uint8_t v) {
        b.resize(n);
        b.visit(0, n, [v](uint8_t* p, size_t c, size_t) {
            std::memset(p, v, c);
            return true;
        });
    };
    SavedConversation c;
    c.cvec = true;
    for (size_t i = 0; i < c.geometry.size(); ++i) c.geometry[i] = (int64_t) i + 1;
    c.layer_lo = 0;
    c.layer_hi = 4;
    c.live.ids = ids;
    c.live.state_a.assign(16, 1);
    c.live.state_b.assign(16, 2);
    c.live.state_c.assign(16, 3);
    c.live.state_d.assign(16, 4);
    c.live.state_e.assign(16, 5);
    ConversationKv kv;
    kv.format = 1;
    kv.cells = 64;
    kv.heads = 2;
    kv.head_dim = 128;
    kv.page_size = 64;
    kv.idx_dim = 128;
    fill_buf(kv.k, (size_t) (kv.cells * kv.heads * kv.head_dim), 7);
    fill_buf(kv.v, (size_t) (kv.cells * kv.heads * kv.head_dim), 8);
    fill_buf(kv.k_scale, (size_t) (kv.cells * kv.heads * 4), 1);
    fill_buf(kv.v_scale, (size_t) (kv.cells * kv.heads * 4), 1);
    c.kv.push_back(std::move(kv));
    return c;
}

uint64_t store_id_for(const std::string& extra) {
    const std::string text = "basalt conversation state qwen4exp cvec " + extra;
    return basalt::core::conversation_store_hash(text.data(), text.size(), 1);
}

}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "basalt-cvec-identity-test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    CHECK(!ec);

    basalt::core::ModelGeometry g{};
    g.n_layers = 4;
    g.n_embd = 8;
    g.hc = 4;

    const fs::path vec_path = tmp / "vec.gguf";
    const fs::path vec_b_path = tmp / "vec_b.gguf";
    const std::vector<float> a1 = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const std::vector<float> a2 = {0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const std::vector<float> b1 = {0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const std::vector<float> b2 = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f};
    write_cvec_gguf(vec_path, a1, a2);
    write_cvec_gguf(vec_b_path, b1, b2);
    const uint64_t len_a = fs::file_size(vec_path);

    // 1. Replacement between load and cache initialization (TOCTOU startup race):
    //    Load vector A, overwrite path with same-length vector B BEFORE opening ConversationStore,
    //    persist under loaded A's identity, then simulate a restart loading B from path.
    Options o;
    o.cvec_files = {{vec_path.string(), 1.0f}};
    o.cvec_mode = 0;   // project
    o.cvec_first = 1;
    o.cvec_last = 2;

    PreparedControlVectors loaded_a;
    std::string err;
    CHECK(prepare_control_vectors(o, g, loaded_a, err));
    CHECK(!loaded_a.identity.empty());

    // Overwrite exact same path with same-length vector B BEFORE initializing disk cache.
    write_cvec_gguf(vec_path, b1, b2);
    CHECK(fs::file_size(vec_path) == len_a);

    const std::string store_dir = (tmp / "store").string();
    std::vector<int32_t> ids(64);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i + 11);
    std::vector<int32_t> prompt = ids;
    prompt.push_back(999);
    const uint64_t id_a = store_id_for(loaded_a.identity);
    {
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(store_dir, id_a, 1ull << 24, err));
        CHECK(st.put(make_conversation(ids), 1ull << 24));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    {
        // Reopening with loaded A's identity finds the saved prefix.
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(store_dir, id_a, 1ull << 24, err));
        CHECK(st.stats().files == 1);
        const auto m = st.best(prompt.data(), prompt.size(), {}, true);
        SavedConversation got;
        CHECK(m.tokens == 64 && st.load(m, got, err));
    }
    {
        // Restart now loads B from vec_path; its loaded-buffer identity must reject A's cached prefix.
        PreparedControlVectors loaded_b;
        CHECK(prepare_control_vectors(o, g, loaded_b, err));
        CHECK(!loaded_b.identity.empty() && loaded_b.identity != loaded_a.identity);
        const uint64_t id_b = store_id_for(loaded_b.identity);
        CHECK(id_b != id_a);
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(store_dir, id_b, 1ull << 24, err));
        CHECK(st.stats().files == 0);
        CHECK(st.best(prompt.data(), prompt.size(), {}, true).tokens == 0);
    }

    // 2. Scale-only change on the identical file must produce a distinct identity and reject stale prefixes.
    write_cvec_gguf(vec_path, a1, a2);
    Options o_scale = o;
    o_scale.cvec_files = {{vec_path.string(), 1.5f}};
    PreparedControlVectors loaded_scale;
    CHECK(prepare_control_vectors(o_scale, g, loaded_scale, err));
    CHECK(loaded_scale.identity != loaded_a.identity);
    {
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(store_dir, store_id_for(loaded_scale.identity), 1ull << 24, err));
        CHECK(st.stats().files == 0);
    }

    // 3. Mode change (project vs add), layer-range change, and multi-file sum all produce distinct identities.
    Options o_add = o;
    o_add.cvec_mode = 1;
    PreparedControlVectors loaded_add;
    CHECK(prepare_control_vectors(o_add, g, loaded_add, err));
    CHECK(loaded_add.identity != loaded_a.identity);

    Options o_range = o;
    o_range.cvec_last = 1;
    PreparedControlVectors loaded_range;
    CHECK(prepare_control_vectors(o_range, g, loaded_range, err));
    CHECK(loaded_range.identity != loaded_a.identity);

    Options o_multi = o;
    o_multi.cvec_files = {{vec_path.string(), 0.5f}, {vec_b_path.string(), 0.5f}};
    PreparedControlVectors loaded_multi;
    CHECK(prepare_control_vectors(o_multi, g, loaded_multi, err));
    CHECK(loaded_multi.identity != loaded_a.identity);

    // 4. -0.0f normalization and invalid buffer rejection.
    std::vector<float> pos_dir(32, 0.0f), neg_dir(32, -0.0f), scales(4, 0.0f);
    scales[1] = 1.0f;
    pos_dir[8] = 1.0f;
    neg_dir[8] = 1.0f;
    CHECK(basalt::kernels::cvec_identity(pos_dir, scales, 0, 1, 2, 8, 4) ==
          basalt::kernels::cvec_identity(neg_dir, scales, 0, 1, 2, 8, 4));
    CHECK(basalt::kernels::cvec_identity({}, {}, 0, 1, 2, 8, 4).empty());
    CHECK(basalt::kernels::cvec_identity(pos_dir, scales, 0, 1, 2, 0, 4).empty());

    fs::remove_all(tmp, ec);
    if (g_fail) {
        std::fprintf(stderr, "qwen4exp_cvec_identity_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("qwen4exp_cvec_identity_test: ok\n");
    return 0;
}
