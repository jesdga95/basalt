// The disk tier of the conversation cache (conversation_store.hpp): a parked image written, matched by its live tokens
// and checkpoints, read back cut at the match (from the write queue and from the files, in a fresh store as after a
// restart; inside a K/V block, on a block's edge and in the tail), refused when a payload byte of a shared block changed
// or the identity differs, written again a turn on with only its new state, stored as of its last checkpoint when its
// live end is a reply past it, the directory kept to its budget (an image larger than the budget not written), an image
// larger than the writer's queue cap not written, and only a chat's root and last three turn-end states written (a cut
// at a state not written goes back to the nearest one before it, refcounts of a shared root kept).
#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {
int failures = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

std::mt19937_64 rng(7);

void fill(CheckpointBytes& b, size_t n) {
    b.resize(n);
    for (auto& x : b) x = (uint8_t) rng();
}
void fill(ConversationBuffer& b, size_t n) {
    b.resize(n);
    b.visit(0, n, [](uint8_t* p, size_t c, size_t) { for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) rng(); return true; });
}
ConversationCheckpoint state(const std::vector<int32_t>& ids, size_t len) {
    ConversationCheckpoint c;
    c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
    fill(c.state_a, (3u << 20) + 123);
    fill(c.state_b, 1024);
    fill(c.state_c, 12 * 3 * 512);
    fill(c.state_d, 12 * 512);
    fill(c.state_e, 12 * 4);
    return c;
}

constexpr int64_t kPage = 64, kHeads = 2, kDim = 128, kIdx = 128;

ConversationKv kv_layer(int64_t tokens, bool index) {
    ConversationKv k;
    k.format = 1;
    k.cells = (tokens + kPage - 1) / kPage * kPage;
    k.heads = kHeads;
    k.head_dim = kDim;
    k.page_size = kPage;
    k.idx_dim = kIdx;
    k.pooled_rows = index ? tokens / basalt::kernels::qsa_real_shapes().idx_block + 1 : 0;
    fill(k.k, (size_t) (k.cells * kHeads * kDim));
    fill(k.v, (size_t) (k.cells * kHeads * kDim));
    fill(k.k_scale, (size_t) (k.cells * kHeads * 4));
    fill(k.v_scale, (size_t) (k.cells * kHeads * 4));
    if (index) fill(k.pooled, (size_t) (k.pooled_rows * kIdx * 4));
    return k;
}

SavedConversation image(const std::vector<int32_t>& ids, const std::vector<size_t>& checks) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = (int64_t) i + 1;
    s.layer_lo = 0;
    s.layer_hi = 48;
    s.live = state(ids, ids.size());
    for (size_t c : checks) s.checkpoints.push_back(state(ids, c));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), false));   // the draft layer: no indexer
    return s;
}

bool prefix_of(const ConversationBuffer& part, const ConversationBuffer& whole) {
    if (part.size() > whole.size()) return false;
    std::vector<uint8_t> a(part.size()), b(part.size());
    return part.read(a.data(), 0, a.size()) && whole.read(b.data(), 0, b.size()) && a == b;
}

uint64_t dir_bytes(const std::string& dir, size_t* count = nullptr) {
    std::vector<basalt::platform::DirFile> files;
    uint64_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) n += f.bytes;
    if (count) *count = files.size();
    return n;
}

bool same_state(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.state_a == b.state_a && a.state_b == b.state_b && a.state_c == b.state_c && a.state_d == b.state_d && a.state_e == b.state_e;
}

// the checks every cut image passes: live = the state at `at`, K/V the prefix up to it
void check_cut(const SavedConversation& got, const SavedConversation& src, int64_t at, const ConversationCheckpoint& want) {
    CHECK((int64_t) got.live.ids.size() == at);
    CHECK(std::equal(got.live.ids.begin(), got.live.ids.end(), src.live.ids.begin()));
    CHECK(same_state(got.live, want));
    CHECK(got.geometry == src.geometry && got.layer_lo == src.layer_lo && got.layer_hi == src.layer_hi);
    CHECK(got.kv.size() == src.kv.size());
    for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
        const ConversationKv& k = got.kv[i];
        CHECK(k.cells == (at + kPage - 1) / kPage * kPage);
        CHECK(k.held_from == src.kv[i].held_from);   // a draft layer's held cells, or not known (-1)
        CHECK(k.k.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.k, src.kv[i].k));
        CHECK(k.v.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.v, src.kv[i].v));
        CHECK(prefix_of(k.k_scale, src.kv[i].k_scale) && prefix_of(k.v_scale, src.kv[i].v_scale));
        const int64_t rows = src.kv[i].pooled_rows > 0 ? at / basalt::kernels::qsa_real_shapes().idx_block + 1 : 0;
        CHECK(k.pooled_rows == rows && k.pooled.size() == (size_t) (rows * kIdx * 4) && prefix_of(k.pooled, src.kv[i].pooled));
    }
    // the chain: the root, then the state at the match once more when it is a checkpoint
    CHECK(!got.checkpoints.empty() && got.checkpoints.front().ids.size() == src.checkpoints.front().ids.size() &&
          same_state(got.checkpoints.front(), src.checkpoints.front()));
    if (at == (int64_t) src.live.ids.size()) {
        CHECK(got.checkpoints.size() == 1);
    } else {
        CHECK(got.checkpoints.size() == 2 && (int64_t) got.checkpoints[1].ids.size() == at &&
              same_state(got.checkpoints[1], want));
    }
}

using Src = ConversationCheckpoint::Source;

// a chat of `ids` with a checkpoint of the given source at each length
SavedConversation chat(const std::vector<int32_t>& ids, const std::vector<std::pair<size_t, Src>>& checks) {
    SavedConversation s = image(ids, {});
    for (const auto& c : checks) {
        s.checkpoints.push_back(state(ids, c.first));
        s.checkpoints.back().source = c.second;
    }
    return s;
}

void copy_state_bytes(ConversationCheckpoint& to, const ConversationCheckpoint& from) {
    to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
}

// state files in `dir` ("<identity>-s<key>.bcs")
size_t state_files(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    size_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) n += f.name.size() > 18 && f.name[17] == 's';
    return n;
}

void remove_dir(const std::string& dir) {
    std::vector<basalt::platform::DirFile> left;
    if (basalt::platform::list_files(dir, left))
        for (const auto& f : left) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
}

// one layer's bytes per cell and per pooled row, read off its whole-extent buffers: the rates a streamed park gives
ConversationRate layer_rate(const ConversationKv& f) {
    ConversationRate r;
    r.cell[0] = f.k.size() / (uint64_t) f.cells;
    r.cell[1] = f.v.size() / (uint64_t) f.cells;
    r.cell[2] = f.k_scale.size() / (uint64_t) f.cells;
    r.cell[3] = f.v_scale.size() / (uint64_t) f.cells;
    r.row = f.pooled_rows > 0 ? f.pooled.size() / (uint64_t) f.pooled_rows : 0;
    return r;
}

// Every layer's buffers cut to the cells past the whole blocks: what a streamed park hands the store as its tail.
void cut_to_tail(SavedConversation& s, const std::vector<ConversationRate>& rates, int64_t tail_from, int64_t ib) {
    for (size_t i = 0; i < s.kv.size(); ++i) {
        ConversationBuffer* bufs[5] = {&s.kv[i].k, &s.kv[i].v, &s.kv[i].k_scale, &s.kv[i].v_scale, &s.kv[i].pooled};
        for (int j = 0; j < 5; ++j) {
            const uint64_t unit = j < 4 ? rates[i].cell[j] : rates[i].row;
            const uint64_t base = j < 4 ? unit * (uint64_t) tail_from : unit * (uint64_t) (tail_from / ib);
            const uint64_t n = bufs[j]->size() > base ? bufs[j]->size() - base : 0;
            std::vector<uint8_t> tmp(n);
            CHECK(n == 0 || bufs[j]->read(tmp.data(), base, n));
            bufs[j]->resize_for_overwrite(n);
            bufs[j]->visit(0, n, [&](uint8_t* q, size_t c, size_t at) {
                std::memcpy(q, tmp.data() + at, c);
                return true;
            });
        }
    }
}

// The block source a streamed park hands the store: one block's cells, in the section order the file records them.
StreamBlockSource block_source(const std::vector<ConversationKv>* kv, const std::vector<ConversationRate>& rates,
                               int64_t ib) {
    return [kv, rates, ib](int64_t b, uint8_t* dst, uint64_t, std::string& error) -> bool {
        const int64_t c0 = b * 4096;
        uint64_t off = 0;
        for (size_t i = 0; i < kv->size(); ++i) {
            const ConversationBuffer* bufs[5] = {&(*kv)[i].k, &(*kv)[i].v, &(*kv)[i].k_scale, &(*kv)[i].v_scale,
                                                 &(*kv)[i].pooled};
            for (int k = 0; k < 5; ++k) {
                const uint64_t unit = k < 4 ? rates[i].cell[k] : rates[i].row;
                const uint64_t base = unit * (uint64_t) (k < 4 ? c0 : c0 / ib);
                const uint64_t n = unit * (uint64_t) (k < 4 ? 4096 : 4096 / ib);
                if (!bufs[k]->read(dst + off, base, n)) { error = "block source read"; return false; }
                off += n;
            }
        }
        return true;
    };
}

// put_streaming writes the same files as put for the same conversation: the block cells drawn one slot at a time
// through the source, the tail and the small parts in the image, the rates given instead of read off the buffers.
// Byte-for-byte, so the reader, the dedup keys and the on-disk store see no difference.
void streamed_parity(const std::string& dir, uint64_t id) {
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation src = image(ids, {2048, 4096, 5000});
    const int64_t ib = 4;
    // the rates the whole-image path reads off the buffers, handed to the streamed one instead
    std::vector<ConversationRate> rates(src.kv.size());
    for (size_t i = 0; i < src.kv.size(); ++i) rates[i] = layer_rate(src.kv[i]);
    // the streamed image: the same small parts, every layer's buffers cut to the tail past the whole blocks
    const int64_t tail_from = (int64_t) (ids.size() / 4096) * 4096;
    SavedConversation streamed = src;
    cut_to_tail(streamed, rates, tail_from, ib);
    // the block source: each block's cells in the section order the file records them, as the GPU side draws them
    StreamBlockSource source = block_source(&src.kv, rates, ib);
    const std::string dirA = dir + "-whole", dirB = dir + "-streamed";
    {
        ConversationStore st;
        st.set_row_cells(ib);
        std::string err;
        CHECK(st.open(dirA, id, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    // What the streamed write puts in the folder: the block cells of every layer - which is exactly the whole image's
    // K/V payload minus the tails the conversation file itself carries (the buffers' bytes() is RAM capacity, so the
    // identity is read off their sizes) - plus the streamed image's own parts.
    auto payload = [](const ConversationKv& f) {
        return f.k.size() + f.v.size() + f.k_scale.size() + f.v_scale.size() + f.pooled.size();
    };
    uint64_t whole_kv = 0, tail_kv = 0;
    for (size_t i = 0; i < src.kv.size(); ++i) { whole_kv += payload(src.kv[i]); tail_kv += payload(streamed.kv[i]); }
    const uint64_t block_bytes = conversation_kv_range_bytes(rates, ib, tail_from);
    CHECK(block_bytes == whole_kv - tail_kv);
    const uint64_t write_bytes = streamed.bytes() + block_bytes;
    {
        ConversationStore st;
        st.set_row_cells(ib);
        std::string err;
        CHECK(st.open(dirB, id, 1ull << 30, err));
        CHECK(st.put_streaming(std::move(streamed), rates, source, 1ull << 30, write_bytes));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    auto read_dir = [](const std::string& d) {
        std::map<std::string, std::vector<uint8_t>> m;
        std::vector<basalt::platform::DirFile> files;
        if (basalt::platform::list_files(d, files))
            for (const auto& f : files) {
                std::vector<uint8_t> buf(f.bytes);
                const int fd = basalt::platform::open_fd_utf8(d + "/" + f.name);
                if (fd >= 0) {
                    if (!buf.empty()) basalt::platform::pread_all(fd, buf.data(), buf.size(), 0);
                    basalt::platform::close_fd(fd);
                }
                m[f.name] = std::move(buf);
            }
        return m;
    };
    const std::map<std::string, std::vector<uint8_t>> a = read_dir(dirA), b = read_dir(dirB);
    CHECK(a.size() == b.size());
    for (const auto& [name, bytes] : a) {
        const auto it = b.find(name);
        CHECK(it != b.end());
        if (it != b.end()) CHECK(it->second == bytes);
    }
    // read_block returns each block's file exactly as the source drew it: the round trip a streamed restore's
    // block loop relies on, read back from the very store put_streaming wrote
    {
        ConversationStore st;
        st.set_row_cells(ib);
        std::string err;
        CHECK(st.open(dirB, id, 1ull << 30, err));
        const auto match = st.best(ids.data(), ids.size(), src.live.imgs, src.cvec);
        CHECK(match.tokens > 0);
        const uint64_t slot_bytes = conversation_block_payload_bytes(rates, src.kv, ib);
        const int64_t nb = tail_from / 4096;
        CHECK(nb > 0);
        std::vector<uint8_t> want(slot_bytes), got(slot_bytes);
        for (int64_t blk = 0; blk < nb; ++blk) {
            CHECK(source(blk, want.data(), slot_bytes, err));
            CHECK(st.read_block(match, blk, got.data(), slot_bytes, err));
            CHECK(want == got);
        }
    }

    // load_streaming reads back what put_streaming wrote: the small parts cut at the match, the rates, and each
    // layer's tail alone.  The prompt is the stored history plus one new token, so the match is the whole
    // conversation - the aligned continuation a streamed restore is built for, and the only match with a state
    // at it short of a checkpoint.
    {
        ConversationStore st;
        st.set_row_cells(ib);
        std::string err;
        CHECK(st.open(dirB, id, 1ull << 30, err));
        std::vector<int32_t> prompt = ids;
        prompt.push_back(-1);
        const auto match = st.best(prompt.data(), prompt.size(), src.live.imgs, src.cvec);
        CHECK(match.tokens == (int64_t) ids.size());
        SavedConversation out;
        std::vector<ConversationRate> got_rates;
        CHECK(st.load_streaming(match, out, got_rates, err));
        // the rates come back exactly as they were handed to put_streaming
        CHECK(got_rates.size() == rates.size());
        for (size_t i = 0; i < rates.size() && i < got_rates.size(); ++i) {
            CHECK(got_rates[i].row == rates[i].row);
            for (int b = 0; b < 4; ++b) CHECK(got_rates[i].cell[b] == rates[i].cell[b]);
        }
        // the small parts: the whole conversation's ids, the live state, the geometry, the root checkpoint
        CHECK((int64_t) out.live.ids.size() == match.tokens);
        CHECK(std::equal(out.live.ids.begin(), out.live.ids.end(), src.live.ids.begin()));
        CHECK(same_state(out.live, src.live));
        CHECK(out.geometry == src.geometry && out.layer_lo == src.layer_lo && out.layer_hi == src.layer_hi);
        CHECK(!out.checkpoints.empty() && out.checkpoints.front().ids.size() == src.checkpoints.front().ids.size() &&
              same_state(out.checkpoints.front(), src.checkpoints.front()));
        // the K/V: each layer's tail alone - the bytes of src's buffers past the whole blocks, at the rates'
        // units, under the full-extent metadata.  (streamed was moved into put_streaming; src is the reference.)
        CHECK(out.kv.size() == src.kv.size());
        for (size_t i = 0; i < out.kv.size() && i < src.kv.size(); ++i) {
            const ConversationKv& got = out.kv[i];
            const ConversationKv& want = src.kv[i];
            CHECK(got.format == want.format && got.cells == want.cells && got.heads == want.heads &&
                  got.head_dim == want.head_dim && got.page_size == want.page_size &&
                  got.pooled_rows == want.pooled_rows && got.idx_dim == want.idx_dim);
            const ConversationBuffer* gb[5] = {&got.k, &got.v, &got.k_scale, &got.v_scale, &got.pooled};
            const ConversationBuffer* wb[5] = {&want.k, &want.v, &want.k_scale, &want.v_scale, &want.pooled};
            for (int j = 0; j < 5; ++j) {
                const uint64_t unit = j < 4 ? rates[i].cell[j] : rates[i].row;
                const uint64_t base = j < 4 ? unit * (uint64_t) tail_from : unit * (uint64_t) (tail_from / ib);
                const uint64_t n = wb[j]->size() > base ? wb[j]->size() - base : 0;
                std::vector<uint8_t> a(n), b(n);
                CHECK(gb[j]->size() == n &&
                      (n == 0 || (gb[j]->read(a.data(), 0, n) && wb[j]->read(b.data(), base, n) && a == b)));
            }
        }
    }
    remove_dir(dirA);
    remove_dir(dirB);
}

// A buffer's bytes, extended: what was there stays byte for byte, the new cells get fresh ones.  This is how a grown
// conversation's K/V is built here - the cells below its earlier park are the same bytes, the ones past it are new.
void grow_buffer(ConversationBuffer& b, size_t extra) {
    if (extra == 0) return;
    const size_t n = b.size();
    std::vector<uint8_t> had(n);
    CHECK(n == 0 || b.read(had.data(), 0, n));
    b.resize_for_overwrite(n + extra);
    b.visit(0, n + extra, [&](uint8_t* q, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) q[i] = at + i < n ? had[at + i] : (uint8_t) rng();
        return true;
    });
}

// Every layer extended to `tokens`: the same bytes per cell and per indexer row, more of both.  The rates coming out
// unchanged is what lets a grown conversation's older blocks hash to the files its earlier park wrote.
void grow_kv(std::vector<ConversationKv>& kv, int64_t tokens) {
    const int64_t cells = (tokens + kPage - 1) / kPage * kPage;
    const int64_t idx_block = basalt::kernels::qsa_real_shapes().idx_block;
    for (ConversationKv& f : kv) {
        const int64_t rows = f.pooled_rows > 0 ? tokens / idx_block + 1 : 0;
        grow_buffer(f.k, (size_t) (cells * kHeads * kDim) - f.k.size());
        grow_buffer(f.v, (size_t) (cells * kHeads * kDim) - f.v.size());
        grow_buffer(f.k_scale, (size_t) (cells * kHeads * 4) - f.k_scale.size());
        grow_buffer(f.v_scale, (size_t) (cells * kHeads * 4) - f.v_scale.size());
        if (rows > 0) grow_buffer(f.pooled, (size_t) (rows * kIdx * 4) - f.pooled.size());
        f.cells = cells;
        f.pooled_rows = rows;
    }
}

// A conversation parked, then grown and parked again: a block file is named by its bytes and the token chain below
// them, so the second write finds the blocks the first one wrote and references them instead of writing them again,
// and the image it publishes still reads back block for block - the shared ones included.  A re-park that rewrote the
// unchanged blocks, or lost their files, shows up here as a folder that grew by more than the one new block, bytes
// that changed under an old name, or a block that no longer matches what its source draws (#1559: a long conversation
// re-parks for the cost of the turn that grew it, not of its whole length).
void grown_repark_reuses_blocks(const std::string& dir, uint64_t id) {
    const std::string d = dir + "-repark";   // its own folder: the entries other tests wrote here are not its business
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const int64_t ib = 4;
    const SavedConversation first = image(ids, {2048, 4096, 5000});
    std::vector<ConversationRate> rates;
    for (const ConversationKv& f : first.kv) rates.push_back(layer_rate(f));

    ConversationStore st;
    st.set_row_cells(ib);
    std::string err;
    CHECK(st.open(d, id, 1ull << 34, err));
    {
        SavedConversation img = first;
        std::vector<ConversationRate> r = rates;
        const int64_t tail_from = (int64_t) (ids.size() / 4096) * 4096;   // 8192: two whole blocks below the tail
        cut_to_tail(img, r, tail_from, ib);
        const uint64_t charge = img.bytes() + conversation_kv_range_bytes(r, ib, tail_from);
        CHECK(st.put_streaming(std::move(img), r, block_source(&first.kv, rates, ib), 1ull << 34, charge));
        st.flush();
    }
    CHECK(st.stats().written == 1);

    // the block files the first park left, by name and byte for byte
    auto block_files = [&]() {
        std::map<std::string, std::vector<uint8_t>> m;
        std::vector<basalt::platform::DirFile> files;
        if (!basalt::platform::list_files(d, files)) return m;
        for (const auto& f : files) {
            if (f.name.size() <= 18 || f.name[17] != 'b') continue;   // "<identity 16 hex>-b<key>.bcs"
            std::vector<uint8_t> buf(f.bytes);
            const int fd = basalt::platform::open_fd_utf8(d + "/" + f.name);
            if (fd >= 0) {
                if (!buf.empty()) basalt::platform::pread_all(fd, buf.data(), buf.size(), 0);
                basalt::platform::close_fd(fd);
            }
            m[f.name] = std::move(buf);
        }
        return m;
    };
    const std::map<std::string, std::vector<uint8_t>> blocks_before = block_files();
    CHECK(blocks_before.size() == 2);
    const uint64_t whole_before = st.stats().whole_bytes, wrote_before = st.stats().written_bytes;

    // the same conversation, 4096 tokens longer: its checkpoints and their states are the first park's, unchanged
    std::vector<int32_t> more = ids;
    for (int32_t t = (int32_t) ids.size(); t < 14096; ++t) more.push_back(t * 7 + 3);
    SavedConversation grown = first;
    grow_kv(grown.kv, 14096);
    grown.live = state(more, more.size());
    std::vector<ConversationRate> grates;
    for (const ConversationKv& f : grown.kv) grates.push_back(layer_rate(f));
    for (size_t i = 0; i < rates.size(); ++i) {   // the invariant the reuse rests on
        CHECK(grates[i].cell[0] == rates[i].cell[0] && grates[i].cell[1] == rates[i].cell[1]);
        CHECK(grates[i].cell[2] == rates[i].cell[2] && grates[i].cell[3] == rates[i].cell[3]);
        CHECK(grates[i].row == rates[i].row);
    }
    {
        SavedConversation img = grown;
        std::vector<ConversationRate> r = grates;
        const int64_t tail_from = (int64_t) (14096 / 4096) * 4096;   // 12288: three whole blocks below the tail
        cut_to_tail(img, r, tail_from, ib);
        const uint64_t charge = img.bytes() + conversation_kv_range_bytes(r, ib, tail_from);
        CHECK(st.put_streaming(std::move(img), r, block_source(&grown.kv, grates, ib), 1ull << 34, charge));
        st.flush();
    }
    CHECK(st.stats().written == 2);

    const std::map<std::string, std::vector<uint8_t>> blocks_after = block_files();
    CHECK(blocks_after.size() == blocks_before.size() + 1);   // exactly the one new block's file
    for (const auto& [name, bytes] : blocks_before) {
        const auto it = blocks_after.find(name);
        CHECK(it != blocks_after.end());
        CHECK(it->second == bytes);   // untouched: the grown park referenced this file, it did not rewrite it
    }
    // the free-space floor is charged a conversation's K/V in full, its shared files counted whole; the folder grew
    // by less than that - the direction that keeps a streamed write's room to land (1f0d8d617)
    CHECK(st.stats().whole_bytes - whole_before > st.stats().written_bytes - wrote_before);

    // the re-published image reads back whole: every block of the grown conversation, the files shared with the first
    // park included, against what the grown conversation's own block source draws
    // the next turn's prompt: the grown conversation and the token it answers with.  A stored conversation is matched
    // only by a query that runs past it - `best` takes an entry's whole id length, never its last token's - and the
    // match coming out at the grown length is the re-park having superseded the shorter image as this chain's best
    std::vector<int32_t> next = more;
    next.push_back((int32_t) more.size() * 7 + 3);
    const auto match = st.best(next.data(), next.size(), grown.live.imgs, grown.cvec);
    CHECK(match.tokens == (int64_t) more.size());
    const uint64_t slot_bytes = conversation_block_payload_bytes(grates, grown.kv, ib);
    const StreamBlockSource source = block_source(&grown.kv, grates, ib);
    std::vector<uint8_t> want(slot_bytes), got(slot_bytes);
    for (int64_t blk = 0; blk < 14096 / 4096; ++blk) {
        CHECK(source(blk, want.data(), slot_bytes, err));
        CHECK(st.read_block(match, blk, got.data(), slot_bytes, err));
        CHECK(want == got);
    }
    st.flush();
    remove_dir(d);
}

// A park's K/V head describes the extent the device held when it was captured, and that runs past the
// conversation's tokens: a session's positions carry the room its next window still needs.  A streamed restore
// validates the image it streams through the seam against layout() at the MATCH's extent, so load_streaming has
// to re-derive cells and pooled rows from the match - as the whole-image load has always done - and read each
// tail section as the prefix of the park's longer one.  Trusting the head is what made every streamed restore of
// a whole-image park fail with "incompatible K/V geometry".
void streamed_read_cuts_to_match(const std::string& dir, uint64_t id) {
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 5);
    const int64_t ib = 4;
    const int64_t tail_from = (int64_t) (ids.size() / 4096) * 4096;
    const int64_t match_cells = ((int64_t) ids.size() + kPage - 1) / kPage * kPage;
    const int64_t slack = 777;                        // the room the session's next window needed at the park
    const int64_t park_cells = ((int64_t) ids.size() + slack + kPage - 1) / kPage * kPage;

    SavedConversation whole = image(ids, {2048, 4096, 5000});
    std::vector<ConversationRate> rates;
    for (const auto& f : whole.kv) rates.push_back(layer_rate(f));
    // grow every layer to the park's extent, keeping the prefix: the rates are per unit, so they do not move
    auto extend = [](ConversationBuffer& b, size_t n, uint8_t tag) {
        const size_t had_n = b.size();
        std::vector<uint8_t> had(had_n);
        CHECK(had_n == 0 || b.read(had.data(), 0, had_n));
        CHECK(n >= had_n);
        b.resize_for_overwrite(n);
        b.visit(0, had_n, [&](uint8_t* p, size_t c, size_t at) { std::memcpy(p, had.data() + at, c); return true; });
        b.visit(had_n, n - had_n, [&](uint8_t* p, size_t c, size_t) {
            for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) (tag + i);   // distinct bytes: a wrong offset fails
            return true;
        });
    };
    for (size_t i = 0; i < whole.kv.size(); ++i) {
        ConversationKv& f = whole.kv[i];
        const int64_t park_rows = f.pooled_rows > 0 ? ((int64_t) ids.size() + slack) / ib + 1 : 0;
        const bool indexed = f.pooled_rows > 0;
        extend(f.k, (size_t) (park_cells * kHeads * kDim), 7);
        extend(f.v, (size_t) (park_cells * kHeads * kDim), 11);
        extend(f.k_scale, (size_t) (park_cells * kHeads * 4), 13);
        extend(f.v_scale, (size_t) (park_cells * kHeads * 4), 17);
        if (indexed) extend(f.pooled, (size_t) (park_rows * kIdx * 4), 19);
        f.cells = park_cells;
        f.pooled_rows = park_rows;
    }

    SavedConversation parked = whole;
    cut_to_tail(parked, rates, tail_from, ib);
    const std::string d = dir + "-slack";
    {
        ConversationStore st;
        st.set_row_cells(ib);
        std::string err;
        CHECK(st.open(d, id, 1ull << 30, err));
        CHECK(st.put_streaming(std::move(parked), rates, block_source(&whole.kv, rates, ib), 1ull << 30,
                               parked.bytes() + conversation_kv_range_bytes(rates, ib, tail_from)));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    {
        ConversationStore st;
        st.set_row_cells(ib);
        std::string err;
        CHECK(st.open(d, id, 1ull << 30, err));
        std::vector<int32_t> prompt = ids;
        prompt.push_back(-1);
        const auto m = st.best(prompt.data(), prompt.size(), whole.live.imgs, whole.cvec);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation out;
        std::vector<ConversationRate> got_rates;
        CHECK(st.load_streaming(m, out, got_rates, err));
        CHECK(out.kv.size() == whole.kv.size());
        for (size_t i = 0; i < out.kv.size(); ++i) {
            const ConversationKv& got = out.kv[i];
            const bool indexed = whole.kv[i].pooled_rows > 0;
            const int64_t want_rows = indexed ? (int64_t) ids.size() / ib + 1 : 0;
            CHECK(got.cells == match_cells);
            CHECK(got.pooled_rows == want_rows);
            CHECK(got.page_size == kPage && got.heads == kHeads && got.idx_dim == kIdx);
            const ConversationBuffer* gb[5] = {&got.k, &got.v, &got.k_scale, &got.v_scale, &got.pooled};
            const ConversationBuffer* wb[5] = {&whole.kv[i].k, &whole.kv[i].v, &whole.kv[i].k_scale,
                                               &whole.kv[i].v_scale, &whole.kv[i].pooled};
            for (int j = 0; j < 5; ++j) {
                const uint64_t unit = j < 4 ? rates[i].cell[j] : rates[i].row;
                const uint64_t base = j < 4 ? unit * (uint64_t) tail_from : unit * (uint64_t) (tail_from / ib);
                const uint64_t units = j < 4 ? (uint64_t) (match_cells - tail_from)
                                             : (uint64_t) (want_rows - tail_from / ib);
                const uint64_t n = unit * units;
                std::vector<uint8_t> a(n), b(n);
                CHECK(gb[j]->size() == n &&
                      (n == 0 || (gb[j]->read(a.data(), 0, n) && wb[j]->read(b.data(), base, n) && a == b)));
            }
        }
    }
    remove_dir(d);
}
}  // namespace

// A model with compressed caches: its layers hold rows of `page_size` cells, no scales or pooled rows, and only one
// part of running state.
void compressed_rows(const std::string& dir) {
    constexpr uint64_t kLatentRow = 1024, kKeyRow = 256;
    std::vector<int32_t> ids(9000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 5);
    const auto running = [&](size_t len) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        fill(c.state_a, 1u << 20);
        return c;
    };
    SavedConversation src;
    src.live = running(ids.size());
    src.checkpoints.push_back(running(4097));
    src.checkpoints.back().source = ConversationCheckpoint::kRoot;
    src.checkpoints.push_back(running(5000));
    for (int ratio : {1, 2, 2, 1}) {
        ConversationKv k;
        const int64_t rows = (int64_t) ids.size() / ratio + 1;
        k.page_size = ratio;
        k.cells = rows * ratio;
        fill(k.k, (size_t) rows * kLatentRow);
        fill(k.v, (size_t) rows * kKeyRow);
        src.kv.push_back(std::move(k));
    }
    const auto check_at = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& c) {
        CHECK((int64_t) got.live.ids.size() == at);
        CHECK(got.live.state_a == c.state_a);
        CHECK(got.kv.size() == src.kv.size());
        for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
            const int64_t r = src.kv[i].page_size, rows = (at + r - 1) / r;
            CHECK(got.kv[i].page_size == r);
            CHECK(got.kv[i].cells == rows * r);
            CHECK(got.kv[i].k.size() == (size_t) rows * kLatentRow);
            CHECK(got.kv[i].v.size() == (size_t) rows * kKeyRow);
            CHECK(prefix_of(got.kv[i].k, src.kv[i].k));
            CHECK(prefix_of(got.kv[i].v, src.kv[i].v));
        }
    };
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(1);
        CHECK(st.open(dir, 77, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    ConversationStore st;   // a restart: only the files
    st.set_row_cells(1);
    CHECK(st.open(dir, 77, 1ull << 30, err));
    std::vector<int32_t> p(ids.begin(), ids.begin() + 4200);
    p.push_back(-5);
    auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 4097);
    SavedConversation got;
    CHECK(st.load(m, got, err));   // odd: the last row of a ratio 2 layer is only half under the match
    check_at(got, 4097, src.checkpoints[0]);
    p.assign(ids.begin(), ids.begin() + 7000);
    p.push_back(-5);
    m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 5000);
    SavedConversation got2;
    CHECK(st.load(m, got2, err));
    check_at(got2, 5000, src.checkpoints[1]);
}

// Cell-major KV with fp16 pooled indexer rows (page_size = 1, row_cells = 4): both the queued-RAM load and a
// restart disk load cut cleanly at positions that are not multiples of row_cells.
void fp16_pooled_rows(const std::string& dir) {
    constexpr int64_t kRowBytes = 656, kPool = 4, kPoolDim = 64, kPoolRowBytes = kPoolDim * 2;
    std::vector<int32_t> ids(9001);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 3);
    auto running = [&](size_t len) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        fill(c.state_a, 1u << 20);
        return c;
    };
    SavedConversation src;
    src.live = running(ids.size());
    src.checkpoints.push_back(running(4097));
    src.checkpoints.back().source = ConversationCheckpoint::kRoot;
    src.checkpoints.push_back(running(5003));
    for (int l = 0; l < 2; ++l) {
        ConversationKv k;
        k.format = 1;
        k.page_size = 1;
        k.cells = (int64_t) ids.size();
        k.pooled_rows = (int64_t) ids.size() / kPool + 1;
        k.idx_dim = kPoolDim;
        fill(k.k, (size_t) k.cells * kRowBytes);
        fill(k.pooled, (size_t) k.pooled_rows * kPoolRowBytes);
        src.kv.push_back(std::move(k));
    }
    const auto check_at = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& c) {
        CHECK((int64_t) got.live.ids.size() == at);
        CHECK(got.live.state_a == c.state_a);
        CHECK(got.kv.size() == src.kv.size());
        const int64_t want_rows = at / kPool + 1;
        for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
            CHECK(got.kv[i].page_size == 1);
            CHECK(got.kv[i].cells == at);
            CHECK(got.kv[i].pooled_rows == want_rows);
            CHECK(got.kv[i].k.size() == (size_t) at * kRowBytes && prefix_of(got.kv[i].k, src.kv[i].k));
            CHECK(got.kv[i].pooled.size() == (size_t) want_rows * kPoolRowBytes &&
                  prefix_of(got.kv[i].pooled, src.kv[i].pooled));
        }
    };
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(kPool);
        CHECK(st.open(dir, 88, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        // read from the write queue before flush (exercises kv_part_bytes on fp16 pooled rows)
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto mq = st.best(q.data(), q.size(), {}, true);
        CHECK(mq.tokens == 4097);
        SavedConversation gotq;
        CHECK(st.load(mq, gotq, err));
        check_at(gotq, 4097, src.checkpoints[0]);
        st.flush();
        CHECK(st.stats().written == 1);
    }
    ConversationStore st;   // fresh store from disk
    st.set_row_cells(kPool);
    CHECK(st.open(dir, 88, 1ull << 30, err));
    std::vector<int32_t> p(ids.begin(), ids.begin() + 6000);
    p.push_back(-5);
    auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 5003);
    SavedConversation got;
    CHECK(st.load(m, got, err));
    check_at(got, 5003, src.checkpoints[1]);
    CHECK(st.stats().files == 1);
}

int main() {
    const std::string dir = basalt::platform::temp_dir() + "/basalt-store-test-" +
                            std::to_string((long long) basalt::platform::process_id());
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation src = [&] {   // its live end far past the last checkpoint
        SavedConversation c = image(ids, {2048, 4096, 5000});
        c.checkpoints[0].source = ConversationCheckpoint::kRoot;
        c.kv.back().held_from = 1234;   // the draft layer's pages hold its own cells from there
        return c;
    }();
    const uint64_t id = 42;
    {
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        CHECK(st.holds(src.live.ids, src.live.imgs, src.cvec));
        // a prompt past the turn checkpoint but off the live tokens: the checkpoint
        std::vector<int32_t> p(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 5000);
        SavedConversation got;
        CHECK(st.load(m, got, err));   // possibly still queued: out of RAM
        check_cut(got, src, 5000, src.checkpoints[2]);
        st.flush();
        CHECK(st.stats().written == 1);
        SavedConversation got2;
        CHECK(st.load(m, got2, err));   // from the files: a whole block and part of the next
        check_cut(got2, src, 5000, src.checkpoints[2]);
        // a cut on the first block's edge: its cells from one block, the pooled row past them from the next
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 4096);
        SavedConversation got3;
        CHECK(st.load(m2, got3, err));
        check_cut(got3, src, 4096, src.checkpoints[1]);
        // another control-vector state or another picture never matches
        CHECK(st.best(p.data(), p.size(), {}, false).tokens == 0);
        CHECK(st.best(p.data(), p.size(), {ConversationImageKey{4500, 9}}, true).tokens == 4096);
    }
    {
        // a fresh store on the same directory: the index comes from the file (as after a restart)
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 10000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        check_cut(got, src, 10000, src.live);
        // another identity sees nothing
        ConversationStore other;
        other.set_row_cells(4);
        CHECK(other.open(dir, id + 1, 1ull << 30, err));
        CHECK(other.best(p.data(), p.size(), {}, true).tokens == 0);
    }
    {
        // the same conversation a turn on, with the bytes it had: only its new state and its tail are written; its live
        // end a reply past the turn's checkpoint, it is stored as of that checkpoint
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> ids2 = ids;
        for (int i = 0; i < 300; ++i) ids2.push_back(91 + i);
        SavedConversation next = src;
        next.live = state(ids2, ids2.size());
        next.checkpoints.push_back(state(ids2, ids.size()));
        next.checkpoints.back().state_a = src.live.state_a;   // the turn's checkpoint: the state the conversation had
        next.checkpoints.back().state_b = src.live.state_b;
        next.checkpoints.back().state_c = src.live.state_c;
        next.checkpoints.back().state_d = src.live.state_d;
        next.checkpoints.back().state_e = src.live.state_e;
        next.live.ids = ids2;
        SavedConversation longer = image(ids2, {});
        for (size_t i = 0; i < next.kv.size(); ++i) {   // the old cells' bytes, then new ones
            ConversationKv k = longer.kv[i];
            const ConversationKv& old = src.kv[i];
            k.held_from = old.held_from;   // a turn on, its draft pages hold its own cells from the same cell
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            const ConversationBuffer* from[5] = {&old.k, &old.v, &old.k_scale, &old.v_scale, &old.pooled};
            for (int b = 0; b < 5; ++b) {
                std::vector<uint8_t> tmp(from[b]->size());
                from[b]->read(tmp.data(), 0, tmp.size());
                to[b]->visit(0, tmp.size(), [&](uint8_t* q, size_t c, size_t at) { std::memcpy(q, tmp.data() + at, c); return true; });
            }
            next.kv[i] = std::move(k);
        }
        const uint64_t before = dir_bytes(dir);
        const SavedConversation keep = next;
        CHECK(st.put(std::move(next), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.written == 1);
        // the turn's checkpoint and its tail; no live state, no block and no old checkpoint again
        CHECK(s.written_bytes < (uint64_t) (keep.live.state_a.size() + 3 * (2u << 20)));
        CHECK(dir_bytes(dir) < before + s.written_bytes);   // the old conversation file is gone
        std::vector<int32_t> p = ids2;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        for (size_t i = 0; i < got.kv.size(); ++i) CHECK(prefix_of(got.kv[i].k, keep.kv[i].k) && prefix_of(got.kv[i].pooled, keep.kv[i].pooled));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
        // the chain keeps the checkpoint the state came from
        CHECK(got.checkpoints.size() == 2 && got.checkpoints.back().ids.size() == ids.size() &&
              same_state(got.checkpoints.back(), src.live));
        // the old turn's prefix still reads back from the shared files
        std::vector<int32_t> q(ids.begin(), ids.begin() + 9500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 5000);
        SavedConversation got2;
        CHECK(st.load(m2, got2, err));
        check_cut(got2, src, 5000, src.checkpoints[2]);
    }
    {
        // a fresh store again: the conversation stored as of its checkpoint reads back from the checkpoint's state file
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
    }
    {
        // one changed payload byte of a shared block: the read fails, the conversation and the block go
        std::vector<basalt::platform::DirFile> files;
        CHECK(basalt::platform::list_files(dir, files));
        std::string block;
        uint64_t block_bytes = 0;
        for (const auto& f : files)
            if (f.name.size() > 18 && f.name[17] == 'b') { block = f.name; block_bytes = f.bytes; }
        CHECK(!block.empty());
        const std::string path = dir + "/" + block;
        std::FILE* f = block.empty() ? nullptr : basalt::platform::open_file_utf8(path, "r+b");
        CHECK(f != nullptr);
        if (f) {
            basalt::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            const int c = std::fgetc(f);
            basalt::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            std::fputc(c ^ 0x5a, f);
            std::fclose(f);
        }
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens > 0);
        SavedConversation got;
        CHECK(!st.load(m, got, err));
        CHECK(st.stats().files == 0);
        uint64_t sz = 0;
        CHECK(!basalt::platform::file_size(path, sz));
    }
    {
        // the budget: a second conversation pushes the least recently used one out
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        SavedConversation a = src;
        const uint64_t one = a.bytes();
        CHECK(st.open(dir, id, one + one / 2, err));
        CHECK(st.put(std::move(a), 1ull << 30));
        st.flush();
        std::vector<int32_t> ids2(ids.size());
        for (size_t i = 0; i < ids2.size(); ++i) ids2[i] = (int32_t) (i * 5 + 1);
        SavedConversation b = image(ids2, {4096});
        CHECK(st.put(std::move(b), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.evicted == 1);
        std::vector<int32_t> p = ids2;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);
        // the same conversation a turn later supersedes it
        std::vector<int32_t> ids3 = ids2;
        for (int i = 0; i < 300; ++i) ids3.push_back(77);
        SavedConversation c = image(ids3, {4096, 10000});
        CHECK(st.put(std::move(c), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1);
        p = ids3;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);   // as of its checkpoint, 300 tokens back
    }
    {
        // only the root and the last three turn ends are written; strides and older turn ends are not
        const std::string d2 = dir + "-keep";
        std::vector<int32_t> a(12000);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (int32_t) (i * 11 + 5);
        const Src T = ConversationCheckpoint::kTurnEnd, P = ConversationCheckpoint::kPeriodic, R = ConversationCheckpoint::kRoot;
        const SavedConversation sa = chat(a, {{1000, R}, {3000, P}, {4000, T}, {5000, P}, {6000, T}, {7000, T},
                                              {8000, T}, {9000, T}, {9500, P}});
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(d2, id, 1ull << 30, err));
            SavedConversation copy = sa;
            CHECK(st.put(std::move(copy), 1ull << 30));
            st.flush();
            CHECK(st.stats().written == 1);
            CHECK(state_files(d2) == 4);   // root 1000, turn ends 7000, 8000, 9000
            // a cut at a state that was not written goes back to the nearest one before it
            std::vector<int32_t> p(a.begin(), a.begin() + 6500);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 1000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(got.live.ids.size() == 1000 && same_state(got.live, sa.checkpoints[0]));
            CHECK(got.kv.size() == sa.kv.size());
            for (size_t i = 0; i < got.kv.size(); ++i)
                CHECK(prefix_of(got.kv[i].k, sa.kv[i].k) && prefix_of(got.kv[i].pooled, sa.kv[i].pooled));
            // past a stride: the turn end before it, with the root beside
            p.assign(a.begin(), a.begin() + 9700);
            p.push_back(-5);
            m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 9000);
            SavedConversation g2;
            CHECK(st.load(m, g2, err));
            CHECK(same_state(g2.live, sa.checkpoints[7]));
            CHECK(g2.checkpoints.size() == 2 && g2.checkpoints[0].ids.size() == 1000 &&
                  g2.checkpoints[0].source == R && same_state(g2.checkpoints[0], sa.checkpoints[0]) &&
                  g2.checkpoints[1].source == T);
            // the live end is a reply past the last turn end: stored as of it
            p = a;
            p.push_back(-5);
            CHECK(st.best(p.data(), p.size(), {}, true).tokens == 9000);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);   // after a restart the kinds come from the file
            CHECK(st.open(d2, id, 1ull << 30, err));
            std::vector<int32_t> p(a.begin(), a.begin() + 8200);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 8000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(same_state(got.live, sa.checkpoints[6]) && got.checkpoints.size() == 2 &&
                  got.checkpoints[0].source == R && got.checkpoints[1].source == T);
        }
        remove_dir(d2);
        // two chats that share a root: its state file is shared, and stays while either chat is stored
        const std::string d3 = dir + "-share";
        std::vector<int32_t> b = a;
        for (size_t i = 1500; i < b.size(); ++i) b[i] = (int32_t) (i * 13 + 2);
        SavedConversation sb = chat(b, {{1000, R}, {7000, T}, {8000, T}, {9000, T}});
        copy_state_bytes(sb.checkpoints[0], sa.checkpoints[0]);
        {
            SavedConversation first = sa;
            ConversationStore probe;
            CHECK(probe.open(d3, id, 1ull << 30, err));
            CHECK(probe.put(std::move(first), 1ull << 30));
            probe.flush();
        }
        const uint64_t one = dir_bytes(d3);
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(d3, id, one + one / 4, err));
        CHECK(st.stats().files == 1 && state_files(d3) == 4);
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 1);   // the first chat went out of the budget
        CHECK(state_files(d3) == 4);   // its three turn ends are gone; the shared root stays with the second
        std::vector<int32_t> p(b.begin(), b.begin() + 7500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 7000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(same_state(got.live, sb.checkpoints[1]) && same_state(got.checkpoints[0], sa.checkpoints[0]));
        remove_dir(d3);
    }
    {
        const std::string dir2 = dir + "-rows";
        compressed_rows(dir2);
        std::vector<basalt::platform::DirFile> rows_left;
        if (basalt::platform::list_files(dir2, rows_left))
            for (const auto& f : rows_left) basalt::platform::remove_file(dir2 + "/" + f.name);
        basalt::platform::remove_file(dir2);
    }
    {
        const std::string dir3 = dir + "-fp16pool";
        fp16_pooled_rows(dir3);
        std::vector<basalt::platform::DirFile> pool_left;
        if (basalt::platform::list_files(dir3, pool_left))
            for (const auto& f : pool_left) basalt::platform::remove_file(dir3 + "/" + f.name);
        basalt::platform::remove_file(dir3);
    }
    {
        // Stale Match::index TOCTOU: erasing an earlier entry shifts indices in entries_.
        // 1) A match on a surviving entry must still resolve to that entry (not its shifted neighbor).
        // 2) A match on a dropped/superseded entry must miss cleanly without loading or deleting its shifted neighbor.
        const std::string dir4 = dir + "-toctou";
        std::string err;
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(dir4, id, 1ull << 30, err));
        auto seq = [](int32_t base, size_t n) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
            return v;
        };
        const std::vector<int32_t> a = seq(10000, 500), b = seq(20000, 500), c = seq(30000, 500);
        const SavedConversation sa = chat(a, {{200, Src::kRoot}, {500, Src::kTurnEnd}}),
                                sb = chat(b, {{200, Src::kRoot}, {500, Src::kTurnEnd}}),
                                sc = chat(c, {{200, Src::kRoot}, {500, Src::kTurnEnd}});
        CHECK(st.put(SavedConversation(sa), 1ull << 30));
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        CHECK(st.put(SavedConversation(sc), 1ull << 30));
        st.flush();

        std::vector<int32_t> pa = a, pb = b;
        pa.push_back(-1);
        pb.push_back(-1);
        const auto ma = st.best(pa.data(), pa.size(), {}, true);
        const auto mb = st.best(pb.data(), pb.size(), {}, true);
        CHECK(ma.tokens == 500 && mb.tokens == 500);

        // Supersede A (drops entry 0, shifting B and C down by 1).
        std::vector<int32_t> a2 = a;
        for (int i = 0; i < 100; ++i) a2.push_back(90000 + i);
        SavedConversation sa2 = chat(a2, {{200, Src::kRoot}, {500, Src::kTurnEnd}, {600, Src::kTurnEnd}});
        CHECK(st.put(std::move(sa2), 1ull << 30));
        st.flush();

        // Surviving match B must load B (not C, which now sits at B's old index).
        SavedConversation got_b;
        CHECK(st.load_bytes(mb) > 0);
        CHECK(st.load(mb, got_b, err));
        CHECK(got_b.live.ids == b && same_state(got_b.live, sb.checkpoints[1]));

        // Stale match A (superseded) must return false without loading B or deleting B from disk.
        const size_t dropped_before = st.stats().dropped;
        SavedConversation got_a;
        CHECK(st.load_bytes(ma) == 0);
        CHECK(!st.load(ma, got_a, err));
        CHECK(st.stats().dropped == dropped_before);

        // Also test mismatched-length neighbor: load() must not hit "no state at the match" and delete the neighbor.
        const std::vector<int32_t> d = seq(40000, 520), e = seq(50000, 700);
        const SavedConversation sd = chat(d, {{200, Src::kRoot}, {520, Src::kTurnEnd}}),
                                se = chat(e, {{300, Src::kRoot}, {700, Src::kTurnEnd}});
        CHECK(st.put(SavedConversation(sd), 1ull << 30));
        CHECK(st.put(SavedConversation(se), 1ull << 30));
        st.flush();
        std::vector<int32_t> pd = d, pe = e;
        pd.push_back(-1);
        pe.push_back(-1);
        const auto md = st.best(pd.data(), pd.size(), {}, true);
        CHECK(md.tokens == 520);
        std::vector<int32_t> d2 = d;
        for (int i = 0; i < 80; ++i) d2.push_back(95000 + i);
        CHECK(st.put(chat(d2, {{200, Src::kRoot}, {520, Src::kTurnEnd}, {600, Src::kTurnEnd}}), 1ull << 30));
        st.flush();
        const size_t dropped_before2 = st.stats().dropped;
        SavedConversation got_d;
        CHECK(!st.load(md, got_d, err));
        CHECK(st.stats().dropped == dropped_before2);
        const auto me = st.best(pe.data(), pe.size(), {}, true);
        SavedConversation got_e;
        CHECK(me.tokens == 700 && st.load(me, got_e, err) && got_e.live.ids == e);
        remove_dir(dir4);
    }
    {
        // Hybrid pooled-only (ratio=128) + per-position (k/v, no pooled rows) layout:
        // verifies multi-block writes, cuts on exact 4096-cell block boundaries, queued & reopened loads.
        const std::string dir5 = dir + "-hybrid";
        remove_dir(dir5);
        constexpr int64_t kRatio = 128, kHcaRow = 528, kDsaRow = 592, kIdxRow = 72;
        std::vector<int32_t> hids(13000);   // > 8192 + kLiveSlack (4096) so the live tail is stored too
        for (size_t i = 0; i < hids.size(); ++i) hids[i] = (int32_t) (i * 31 + 7);
        SavedConversation hsrc;
        hsrc.live = state(hids, hids.size());
        for (size_t ck : {size_t(2048), size_t(4096), size_t(5000), size_t(8192)})
            hsrc.checkpoints.push_back(state(hids, ck));
        hsrc.checkpoints[0].source = ConversationCheckpoint::kRoot;
        // Layer 0: HCA compressed cache (pooled-only, k/v empty)
        {
            ConversationKv k;
            k.format = 1;
            k.page_size = 1;
            k.cells = (int64_t) hids.size();
            k.heads = 1;
            k.head_dim = 512;
            k.idx_dim = 512;
            k.pooled_rows = k.cells / kRatio + 1;
            fill(k.pooled, (size_t) (k.pooled_rows * kHcaRow));
            hsrc.kv.push_back(std::move(k));
        }
        // Layer 1: DSA latent + indexer cache (k/v per position, pooled_rows = 0)
        {
            ConversationKv k;
            k.format = 1;
            k.page_size = 1;
            k.cells = (int64_t) hids.size();
            k.heads = 1;
            k.head_dim = 576;
            k.idx_dim = 128;
            k.pooled_rows = 0;
            fill(k.k, (size_t) (k.cells * kDsaRow));
            fill(k.v, (size_t) (k.cells * kIdxRow));
            hsrc.kv.push_back(std::move(k));
        }
        auto check_hybrid = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& want) {
            CHECK((int64_t) got.live.ids.size() == at && same_state(got.live, want));
            CHECK(got.kv.size() == 2);
            if (got.kv.size() != 2) return;
            const ConversationKv& hca = got.kv[0];
            const int64_t rows = at / kRatio + 1;
            CHECK(hca.format == 1 && hca.page_size == 1 && hca.cells == at && hca.pooled_rows == rows);
            CHECK(hca.k.size() == 0 && hca.v.size() == 0 && hca.pooled.size() == (size_t) (rows * kHcaRow));
            CHECK(prefix_of(hca.pooled, hsrc.kv[0].pooled));
            const ConversationKv& dsa = got.kv[1];
            CHECK(dsa.format == 1 && dsa.page_size == 1 && dsa.cells == at && dsa.pooled_rows == 0);
            CHECK(dsa.k.size() == (size_t) (at * kDsaRow) && dsa.v.size() == (size_t) (at * kIdxRow) && dsa.pooled.size() == 0);
            CHECK(prefix_of(dsa.k, hsrc.kv[1].k) && prefix_of(dsa.v, hsrc.kv[1].v));
        };
        {
            ConversationStore st;
            st.set_row_cells(kRatio);
            std::string err;
            CHECK(st.open(dir5, 99, 1ull << 30, err));
            CHECK(st.put(SavedConversation(hsrc), 1ull << 30));
            // Queued RAM cut at 5000
            std::vector<int32_t> p5(hids.begin(), hids.begin() + 6000);
            p5.push_back(-9);
            auto m5 = st.best(p5.data(), p5.size(), {}, true);
            CHECK(m5.tokens == 5000);
            SavedConversation got;
            CHECK(st.load(m5, got, err));
            check_hybrid(got, 5000, hsrc.checkpoints[2]);
            st.flush();
            CHECK(st.stats().written == 1);
            // Disk cuts at 4096 (block edge), 5000 (mid-block), 8192 (second block edge)
            for (const auto& [cut_at, ck_idx] : std::vector<std::pair<int64_t, size_t>>{{4096, 1}, {5000, 2}, {8192, 3}}) {
                std::vector<int32_t> pc(hids.begin(), hids.begin() + (size_t) cut_at + 100);
                pc.push_back(-9);
                auto mc = st.best(pc.data(), pc.size(), {}, true);
                CHECK(mc.tokens == cut_at);
                SavedConversation gc;
                CHECK(st.load(mc, gc, err));
                check_hybrid(gc, cut_at, hsrc.checkpoints[ck_idx]);
            }
        }
        {
            // Reopen store and load full 13000-token live conversation (3 blocks + tail) from disk
            ConversationStore st;
            st.set_row_cells(kRatio);
            std::string err;
            CHECK(st.open(dir5, 99, 1ull << 30, err));
            std::vector<int32_t> pf = hids;
            pf.push_back(-9);
            auto mf = st.best(pf.data(), pf.size(), {}, true);
            CHECK(mf.tokens == 13000);
            SavedConversation gf;
            CHECK(st.load(mf, gf, err));
            check_hybrid(gf, 13000, hsrc.live);
        }
        remove_dir(dir5);
    }
    {
        // Queue cap & disk fits overflow guards, row_cells == 0 guard, and corrupt shared part cascading drop.
        const std::string dir6 = dir + "-hardening";
        std::string err;
        ConversationStore st;
        st.set_row_cells(0);   // must clamp to >= 1 instead of dividing by zero
        CHECK(st.open(dir6, id, 1ull << 30, err));
        CHECK(!st.fits(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max()));

        auto seq = [](int32_t base, size_t n) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
            return v;
        };
        const std::vector<int32_t> a = seq(60000, 600);
        SavedConversation sa = chat(a, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        // Keep only non-pooled K/V so row_cells == 0 (clamped to 1) round-trips cleanly without divide-by-zero.
        sa.kv = {kv_layer((int64_t) a.size(), false)};

        // The queue's cap bounds the images on their way to the disk together, so also each alone (no uint64 wrap at
        // either end).
        CHECK(conversation_queue_takes(0, 4ull << 30, 4ull << 30));
        CHECK(!conversation_queue_takes(0, (4ull << 30) + 1, 4ull << 30));
        CHECK(conversation_queue_takes(1ull << 30, 3ull << 30, 4ull << 30));
        CHECK(!conversation_queue_takes(1ull << 30, (3ull << 30) + 1, 4ull << 30));
        CHECK(!conversation_queue_takes(0, 1, 0));
        CHECK(!conversation_queue_takes(0, std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max() - 1));
        CHECK(!conversation_queue_takes(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(),
                                        std::numeric_limits<uint64_t>::max()));

        // An image larger than the cap is not written, whatever the budget and the volume hold.
        CHECK(!st.fits(sa.bytes(), 16));
        CHECK(!st.takes(sa.bytes(), 16));
        CHECK(!st.put(SavedConversation(sa), 16));
        CHECK(st.queued_bytes() == 0);
        st.flush();
        CHECK(st.stats().files == 0 && st.stats().written == 0);

        // One the cap holds exactly is.
        CHECK(st.takes(sa.bytes(), sa.bytes()));
        CHECK(st.put(SavedConversation(sa), sa.bytes()));
        st.flush();
        CHECK(st.queued_bytes() == 0);
        CHECK(st.stats().files == 1 && st.stats().written == 1);

        // Load with row_cells == 0 works cleanly without divide-by-zero.
        std::vector<int32_t> pa = a;
        pa.push_back(-1);
        const auto ma = st.best(pa.data(), pa.size(), {}, true);
        CHECK(ma.tokens == 600 && st.load_bytes(ma) > 0);
        SavedConversation got_ok;
        CHECK(st.load(ma, got_ok, err) && got_ok.live.ids == a);
        remove_dir(dir6);

        // An image larger than the whole budget is not written: it would push every other conversation out, then
        // itself. The conversation the store holds stays.
        const std::string dir8 = dir + "-over-budget";
        const std::vector<int32_t> big_ids = seq(90000, 20000);
        const SavedConversation big = chat(big_ids, {{200, Src::kRoot}, {20000, Src::kTurnEnd}});
        const uint64_t budget8 = sa.bytes() * 2;
        CHECK(big.bytes() > budget8);
        ConversationStore st8;
        st8.set_row_cells(4);
        CHECK(st8.open(dir8, id, budget8, err));
        CHECK(st8.put(SavedConversation(sa), 1ull << 30));
        st8.flush();
        CHECK(!st8.fits(big.bytes(), 1ull << 30));
        CHECK(!st8.put(SavedConversation(big), 1ull << 30));
        CHECK(st8.queued_bytes() == 0);
        st8.flush();
        CHECK(st8.stats().files == 1 && st8.stats().written == 1 && st8.stats().evicted == 0);
        std::vector<int32_t> pbig = big_ids;
        pbig.push_back(-1);
        CHECK(st8.best(pbig.data(), pbig.size(), {}, true).tokens == 0);
        CHECK(st8.best(pa.data(), pa.size(), {}, true).tokens == 600);
        remove_dir(dir8);

        // Corrupt a shared root state file referenced by two chats: loading the first must fail,
        // delete the corrupt state file, drop BOTH on-disk entries referencing it, and GC their orphaned parts.
        const std::string dir7 = dir + "-corrupt-shared";
        ConversationStore st2;
        st2.set_row_cells(4);
        CHECK(st2.open(dir7, id, 1ull << 30, err));
        std::vector<int32_t> lb = a;
        for (size_t i = 300; i < lb.size(); ++i) lb[i] = 70000 + (int32_t) i;
        SavedConversation ra = chat(a, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        SavedConversation rb = chat(lb, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        ra.checkpoints[0].state_a.assign(65536, 0x33);   // distinct small size so the shared root file is uniquely identifiable
        copy_state_bytes(rb.checkpoints[0], ra.checkpoints[0]);
        CHECK(st2.put(SavedConversation(ra), 1ull << 30));
        CHECK(st2.put(SavedConversation(rb), 1ull << 30));
        st2.flush();
        CHECK(st2.stats().files == 2 && state_files(dir7) == 3);

        std::vector<basalt::platform::DirFile> files7;
        CHECK(basalt::platform::list_files(dir7, files7));
        std::string root_file;
        uint64_t root_bytes = std::numeric_limits<uint64_t>::max();
        for (const auto& f : files7) {
            if (f.name.size() > 18 && f.name[17] == 's' && f.bytes < root_bytes) {
                root_file = dir7 + "/" + f.name;
                root_bytes = f.bytes;
            }
        }
        CHECK(!root_file.empty() && root_bytes > 8192 && root_bytes < (1u << 20));
        {
            std::FILE* fp = basalt::platform::open_file_utf8(root_file, "r+b");
            CHECK(fp != nullptr);
            if (fp) {
                CHECK(basalt::platform::fseek64(fp, (int64_t) root_bytes - 4096, SEEK_SET) == 0);
                const int c = std::fgetc(fp);
                CHECK(c != EOF);
                CHECK(basalt::platform::fseek64(fp, (int64_t) root_bytes - 4096, SEEK_SET) == 0);
                CHECK(std::fputc(c ^ 0x5a, fp) != EOF);
                std::fclose(fp);
            }
        }
        std::vector<int32_t> qa(a.begin(), a.begin() + 250);
        qa.push_back(-9);
        const auto mra = st2.best(qa.data(), qa.size(), {}, true);
        CHECK(mra.tokens == 200);
        SavedConversation dummy;
        CHECK(!st2.load(mra, dummy, err));
        CHECK(st2.stats().files == 0 && state_files(dir7) == 0);
        std::vector<int32_t> qb(lb.begin(), lb.begin() + 250);
        qb.push_back(-9);
        CHECK(st2.best(qb.data(), qb.size(), {}, true).tokens == 0);
        remove_dir(dir7);
    }

    // put_streaming reproduces put's files byte for byte (the streamed-park write path)
    streamed_parity(dir, id);
    // a streamed read cuts the park's longer K/V extent back to the match (the streamed-restore read path)
    streamed_read_cuts_to_match(dir, id);
    // a grown conversation's second park references the block files the first one wrote, and still reads back whole
    grown_repark_reuses_blocks(dir, id);
    std::vector<basalt::platform::DirFile> left;
    if (basalt::platform::list_files(dir, left))
        for (const auto& f : left) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
    if (failures) {
        std::fprintf(stderr, "conversation_store_test: %d failures\n", failures);
        return 1;
    }
    std::printf("conversation_store_test: ok\n");
    return 0;
}
