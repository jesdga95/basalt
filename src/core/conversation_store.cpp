// src/core/conversation_store.cpp - see include/basalt/core/conversation_store.hpp.
//
// Three kinds of file share one container (little-endian, every offset a multiple of 4096):
//   header (4096 B)       magic, version, file kind, identity, keys, geometry, counts, table and hash-table places
//   section table         one Section per payload part: kind, owner (a checkpoint, the live state, a K/V layer),
//                         offset, bytes, its first block hash, kind fields (a K/V layer's format and extents in its
//                         head section's meta[0..6]; meta[7] one past the first cell a draft layer's pages hold as
//                         written, 0 when not known, which is what a writer that leaves meta[7] zero records)
//   block hashes          one per 1 MiB block of every section, in section order
//   payload               each section at its own aligned offset, zero padded to 4096
// A conversation file `<identity>-<key>.bcs` holds the live tokens, pictures and state, the checkpoint lengths with
// their state files' keys, the K/V layers' shapes, the K/V past its last whole block and the keys of the blocks below.
// A block file `<identity>-b<key>.bcs` holds kBlockCells cells of every K/V layer, a state file `<identity>-s<key>.bcs`
// one checkpoint's state.  Both are keyed by the token prefix they belong to and by their bytes, so a conversation
// written again a few turns on, or another one that starts the same way with the same bytes, refers to the files that
// are there and writes only the new ones.  Block and state files nobody refers to are removed between writes.
// A conversation stores the state of its root checkpoint (the end of the system prompt) and of its last kTurnStates
// turn ends; the checkpoints a stride inside a long prompt and older turn ends are not written.
#include "basalt/core/conversation_store.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>

namespace basalt::core {

namespace {

constexpr char kMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'C', 'V'};
constexpr uint64_t kAlign = 4096;
constexpr uint64_t kBlock = 1ull << 20;    // one hash per block
constexpr uint64_t kStage = 8ull << 20;    // one write
constexpr uint64_t kPiece = 4ull << 20;    // one read
constexpr int kReaders = 8;                // reads in flight
constexpr uint64_t kSpaceFloor = 4ull << 30;   // a write leaves this much of the volume free
constexpr int64_t kBlockCells = 4096;      // K/V cells per block file
constexpr int64_t kOrphanAge = 60;         // seconds: a younger unreferenced file may be another process's write
constexpr int kTurnStates = 3;             // turn-end states a stored conversation keeps beside its root
constexpr int64_t kLiveSlack = 4096;       // a live end at most this far past the last checkpoint is stored as of it
constexpr uint32_t kLive = 0xFFFFFFFFu;
const char* const kExt = ".bcs";

enum FileKind : uint32_t { kConversationFile = 0, kBlockFile = 1, kStateFile = 2 };

enum Kind : uint32_t {
    kIds = 1, kImgs = 2, kCheck = 3, kRefs = 4,
    kGdn = 10, kPle = 11, kTails = 12, kDead = 13, kBlockPos = 14,
    kKvHead = 20, kK = 21, kV = 22, kKs = 23, kVs = 24, kPooled = 25, kKvRate = 26,
};

struct Header {
    char magic[8];
    uint32_t version, header_bytes;
    uint32_t file_kind, cvec;
    uint64_t identity, key, prefix_key, file_bytes;
    int64_t geometry[18];
    int64_t layer_lo, layer_hi;
    int64_t n_ids, n_imgs, n_checks, n_kv;
    int64_t block_cells, n_blocks, position;   // a block's index, a state's tokens
    uint32_t n_sections, pad;
    uint64_t table_offset, table_bytes, hash_offset, hash_count;
    uint64_t table_hash, hashes_hash, header_hash;
};
static_assert(sizeof(Header) <= kAlign, "the header fits its block");

struct Section {
    uint32_t kind, index;
    uint64_t offset, bytes, first_hash;
    int64_t meta[8];
};
static_assert(sizeof(Section) == 96, "a fixed section record");

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
uint64_t blocks_of(uint64_t bytes) { return bytes == 0 ? 0 : (bytes - 1) / kBlock + 1; }

bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

constexpr uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P3 = 1609587929392839161ull,
                   P4 = 9650029242287828579ull, P5 = 2870177450012600261ull;
inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t round1(uint64_t acc, uint64_t in) { return rotl(acc + in * P2, 31) * P1; }
inline uint64_t merge(uint64_t acc, uint64_t v) { return (acc ^ round1(0, v)) * P1 + P4; }
inline uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t load32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

std::string hex16(uint64_t v) {
    char b[17];
    for (int i = 15; i >= 0; --i, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
    b[16] = 0;
    return b;
}

using Aligned = ConversationStoreBuffer;

// an open file for positional reads: unbuffered when the platform gives that, else cached
struct ReadFd {
    int fd = -1;
    explicit ReadFd(const std::string& path) {
        fd = basalt::platform::open_unbuffered(path);
        if (fd < 0) fd = basalt::platform::open_fd_utf8(path);
    }
    ~ReadFd() { close(); }
    void close() {   // before the file is removed: an open file cannot be deleted everywhere
        basalt::platform::close_fd(fd);
        fd = -1;
    }
    ReadFd(const ReadFd&) = delete;
    ReadFd& operator=(const ReadFd&) = delete;
};

uint64_t key_of(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, bool cvec) {
    uint64_t h = conversation_store_hash(ids, n * sizeof(int32_t), cvec ? 1 : 2);
    for (const auto& k : imgs) {
        if (k.start >= (int64_t) n) continue;
        h = conversation_store_hash(&k.start, sizeof k.start, h);
        h = conversation_store_hash(&k.hash, sizeof k.hash, h);
    }
    return h;
}

uint64_t key_of(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) {
    return key_of(ids.data(), ids.size(), imgs, cvec);
}

// the images of `all` that start before `tokens`
std::vector<ConversationImageKey> imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens) {
    std::vector<ConversationImageKey> v;
    for (const auto& k : all) if (k.start < tokens) v.push_back(k);
    return v;
}

size_t count_imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens) {
    size_t n = 0;
    for (const auto& k : all)
        if (k.start < tokens) ++n;
    return n;
}

std::string conversation_name(uint64_t identity, uint64_t key) { return hex16(identity) + "-" + hex16(key) + kExt; }
std::string part_name(uint64_t identity, char kind, uint64_t key) {
    return hex16(identity) + "-" + kind + hex16(key) + kExt;
}

// a part file's key: its token prefix and its bytes (the sections' shapes and their block hashes)
uint64_t content_key(const std::vector<Section>& table, const std::vector<uint64_t>& hashes, uint64_t prefix_key) {
    uint64_t h = 17;
    for (const Section& s : table) {
        const uint64_t shape[3] = {s.kind, s.index, s.bytes};
        h = conversation_store_hash(shape, sizeof shape, h);
    }
    h = conversation_store_hash(hashes.data(), hashes.size() * 8, h);
    return conversation_store_hash(&h, sizeof h, prefix_key);
}

// one section to write and where its bytes come from: bytes [base, base + s.bytes) of `from`
struct Src {
    Section s{};
    ConversationBytes from;
    uint64_t base = 0;
    bool copy(uint64_t o, uint8_t* d, uint64_t n) const { return from.read && from.read(base + o, d, n); }
    const uint8_t* view(uint64_t o, uint64_t n) const { return from.view ? from.view(base + o, n) : nullptr; }
};
using Srcs = std::vector<Src>;

Section& add(Srcs& v, uint32_t kind, uint32_t index, uint64_t n, ConversationBytes from = {}, uint64_t base = 0) {
    Src s;
    std::memset(&s.s, 0, sizeof s.s);
    s.s.kind = kind;
    s.s.index = index;
    s.s.bytes = n;
    s.from = std::move(from);
    s.base = base;
    v.push_back(std::move(s));
    return v.back().s;
}

// bytes in host memory, read in place
ConversationBytes host_bytes(const void* data, uint64_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    ConversationBytes b;
    b.size = n;
    b.read = [p](uint64_t o, uint8_t* d, uint64_t c) {
        std::memcpy(d, p + o, c);
        return true;
    };
    b.view = [p](uint64_t o, uint64_t) -> const uint8_t* { return p + o; };
    return b;
}

// a segmented buffer's bytes: in place where a piece lies in one segment
ConversationBytes buffer_bytes(const ConversationBuffer& buf) {
    ConversationBytes b;
    b.size = buf.size();
    b.read = [&buf](uint64_t o, uint8_t* d, uint64_t c) { return buf.read(d, o, c); };
    b.view = [&buf](uint64_t o, uint64_t c) -> const uint8_t* {
        const uint8_t* r = nullptr;
        buf.visit(o, c, [&](const uint8_t* p, size_t got, size_t) {
            if (got == c) r = p;
            return false;   // the first piece only: contiguous or not
        });
        return r;
    };
    return b;
}

std::array<ConversationBytes, 5> state_bytes(const ConversationCheckpoint& c) {
    return {host_bytes(c.state_a.data(), c.state_a.size()), host_bytes(c.state_b.data(), c.state_b.size()),
            host_bytes(c.state_c.data(), c.state_c.size()), host_bytes(c.state_d.data(), c.state_d.size()),
            host_bytes(c.state_e.data(), c.state_e.size())};
}

uint64_t state_size(const ConversationCheckpoint& c) {
    return c.state_a.size() + c.state_b.size() + c.state_c.size() + c.state_d.size() + c.state_e.size();
}

// an image in RAM as a write reads it
ConversationSource image_source(const SavedConversation& img) {
    ConversationSource s;
    s.geometry = img.geometry;
    s.layer_lo = img.layer_lo;
    s.layer_hi = img.layer_hi;
    s.cvec = img.cvec;
    s.ids = &img.live.ids;
    s.imgs = &img.live.imgs;
    for (const auto& c : img.checkpoints) s.checkpoints.push_back(&c);
    s.live = state_bytes(img.live);
    for (const ConversationKv& kv : img.kv) {
        ConversationKvSource k;
        k.format = kv.format;
        k.cells = kv.cells;
        k.heads = kv.heads;
        k.head_dim = kv.head_dim;
        k.page_size = kv.page_size;
        k.pooled_rows = kv.pooled_rows;
        k.idx_dim = kv.idx_dim;
        k.held_from = kv.held_from;
        k.parts = {buffer_bytes(kv.k), buffer_bytes(kv.v), buffer_bytes(kv.k_scale), buffer_bytes(kv.v_scale),
                   buffer_bytes(kv.pooled)};
        s.kv.push_back(std::move(k));
    }
    return s;
}

void add_state(Srcs& v, const std::array<ConversationBytes, 5>& state, uint32_t index) {
    for (int k = 0; k < 5; ++k) add(v, kGdn + k, index, state[(size_t) k].size, state[(size_t) k]);
}

// the table of `srcs` with each section's first block hash; the number of block hashes
uint64_t number_blocks(Srcs& srcs) {
    uint64_t n = 0;
    for (auto& s : srcs) { s.s.first_hash = n; n += blocks_of(s.s.bytes); }
    return n;
}

std::vector<Section> table_of(const Srcs& srcs) {
    std::vector<Section> t;
    for (const auto& s : srcs) t.push_back(s.s);
    return t;
}

// the block hashes of `srcs` (numbered): read in place where the source is contiguous, else copied to `stage`; false
// when a copy failed
bool hash_srcs(const Srcs& srcs, Aligned& stage, std::vector<uint64_t>& hashes) {
    uint64_t n_hashes = 0;
    for (const auto& s : srcs) n_hashes += blocks_of(s.s.bytes);
    hashes.assign(n_hashes, 0);
    for (const auto& s : srcs)
        for (uint64_t from = 0; from < s.s.bytes; from += kBlock) {
            const uint64_t n = std::min(kBlock, s.s.bytes - from);
            const uint8_t* p = s.view(from, n);
            if (p == nullptr) {
                if (!s.copy(from, stage.data(), n)) return false;
                p = stage.data();
            }
            hashes[s.s.first_hash + from / kBlock] = conversation_store_hash(p, n, s.s.kind * 131 + s.s.index);
        }
    return true;
}

// the temporary file a write of `path` goes through, in the same directory
std::string temp_path(const std::string& path) {
    return path + "." + std::to_string((long long) basalt::platform::process_id()) + ".tmp";
}

// `tmp`, written whole, becomes `path`
bool place(const std::string& tmp, const std::string& path, std::string& error) {
    if (basalt::platform::rename_replace(tmp, path)) return true;
    basalt::platform::remove_file(tmp);
    error = "cannot write " + tmp;
    return false;
}

// Writes `srcs` (numbered) under `h` (kind, identity, keys and counts set) to the temporary file `tmp`, which the
// caller puts in place.  `hashes`: the block hashes when known, else computed on the way.  The file's size in
// `file_bytes`.
bool write_container(const std::string& tmp, Header h, Srcs& srcs, std::vector<uint64_t>* known, Aligned& stage,
                     uint64_t& file_bytes, std::string& error) {
    std::memcpy(h.magic, kMagic, sizeof kMagic);
    h.version = kConversationFormat;
    h.header_bytes = kAlign;
    h.n_sections = (uint32_t) srcs.size();
    h.table_offset = kAlign;
    h.table_bytes = (uint64_t) srcs.size() * sizeof(Section);
    h.hash_offset = align_up(h.table_offset + h.table_bytes, kAlign);
    h.hash_count = number_blocks(srcs);
    uint64_t at = align_up(h.hash_offset + h.hash_count * 8, kAlign);
    const uint64_t payload_at = at;
    for (auto& s : srcs) { s.s.offset = at; at = align_up(at + s.s.bytes, kAlign); }
    h.file_bytes = at;
    file_bytes = at;
    struct File {   // closed, and removed unless it was written whole, whichever way this ends
        int fd = -1;
        const std::string& path;
        bool whole = false;
        ~File() {
            if (fd < 0) return;
            basalt::platform::close_fd(fd);
            try {   // a failed allocation leaves the file to the orphan pass of a later open
                if (!whole) basalt::platform::remove_file(path);
            } catch (const std::bad_alloc&) {
            }
        }
    } file{basalt::platform::open_write_unbuffered(tmp), tmp};
    if (file.fd < 0) file.fd = basalt::platform::open_write_utf8(tmp);
    const int fd = file.fd;
    if (fd < 0) { error = "cannot create " + tmp; return false; }
    std::vector<uint64_t> own;
    std::vector<uint64_t>& hashes = known ? *known : own;
    if (!known) hashes.assign(h.hash_count, 0);
    bool ok = stage.p != nullptr && hashes.size() == h.hash_count, copied = true;
    for (const auto& s : srcs) {
        for (uint64_t from = 0; ok && from < s.s.bytes; from += kStage) {
            const uint64_t n = std::min(kStage, s.s.bytes - from), len = align_up(n, kAlign);
            if (!s.copy(from, stage.data(), n)) { ok = copied = false; break; }
            if (len > n) std::memset(stage.data() + n, 0, len - n);
            if (!known)
                for (uint64_t b = 0; b < n; b += kBlock)
                    hashes[s.s.first_hash + (from + b) / kBlock] =
                        conversation_store_hash(stage.data() + b, std::min(kBlock, n - b), s.s.kind * 131 + s.s.index);
            ok = basalt::platform::pwrite_all(fd, stage.data(), len, s.s.offset + from);
        }
    }
    const std::vector<Section> table = table_of(srcs);
    h.table_hash = conversation_store_hash(table.data(), h.table_bytes, 11);
    h.hashes_hash = conversation_store_hash(hashes.data(), h.hash_count * 8, 13);
    h.header_hash = 0;
    h.header_hash = conversation_store_hash(&h, sizeof h, 7);
    if (ok) {
        Aligned meta(payload_at);
        ok = meta.p != nullptr;
        if (ok) {
            std::memset(meta.data(), 0, payload_at);
            std::memcpy(meta.data(), &h, sizeof h);
            std::memcpy(meta.data() + h.table_offset, table.data(), h.table_bytes);
            std::memcpy(meta.data() + h.hash_offset, hashes.data(), h.hash_count * 8);
            ok = basalt::platform::pwrite_all(fd, meta.data(), payload_at, 0);
        }
    }
    file.whole = ok && basalt::platform::sync_fd(fd);
    if (!file.whole) error = copied ? "cannot write " + tmp : "cannot read the state to write";
    return file.whole;
}

}  // namespace

uint64_t conversation_store_hash(const void* data, size_t n, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + n;
    uint64_t h;
    if (n >= 32) {
        uint64_t a = seed + P1 + P2, b = seed + P2, c = seed, d = seed - P1;
        const uint8_t* const limit = end - 32;
        do {
            a = round1(a, load64(p)); b = round1(b, load64(p + 8));
            c = round1(c, load64(p + 16)); d = round1(d, load64(p + 24));
            p += 32;
        } while (p <= limit);
        h = rotl(a, 1) + rotl(b, 7) + rotl(c, 12) + rotl(d, 18);
        h = merge(h, a); h = merge(h, b); h = merge(h, c); h = merge(h, d);
    } else {
        h = seed + P5;
    }
    h += (uint64_t) n;
    for (; p + 8 <= end; p += 8) h = rotl(h ^ round1(0, load64(p)), 27) * P1 + P4;
    if (p + 4 <= end) { h = rotl(h ^ (uint64_t) load32(p) * P1, 23) * P2 + P3; p += 4; }
    for (; p < end; ++p) h = rotl(h ^ (uint64_t) *p * P5, 11) * P1;
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

// ------------------------------------------------------------------------------------------------ index entries

struct ConversationStore::Job {
    SavedConversation image;                  ///< what put() queued (empty for a write())
    std::string name;
    uint64_t key = 0, bytes = 0;
    std::vector<std::string> held;            ///< part files it refers to, counted while it is written
    std::vector<uint64_t> blocks, check_keys;
};

struct ConversationStore::Entry {
    uint64_t id = 0;                          ///< monotonic entry identity (stable across vector erasures)
    std::string name;                         ///< file name in the directory
    uint64_t key = 0, bytes = 0, used = 0;
    bool mine = true;                         ///< written under this identity (others count for the budget only)
    bool cvec = true;
    std::vector<int32_t> ids;                 ///< live tokens
    std::vector<ConversationImageKey> imgs;   ///< live pictures
    std::vector<int64_t> checks;              ///< checkpoint lengths, in stored order
    std::vector<uint64_t> check_keys;         ///< each checkpoint's state file
    std::vector<uint8_t> sources;             ///< what took each checkpoint (ConversationCheckpoint::Source)
    std::vector<uint64_t> blocks;             ///< the K/V block files, in cell order
    std::vector<std::string> refs;            ///< the part files counted for it
    std::vector<Section> table;               ///< the file's sections (empty while queued)
    Header head{};
    std::shared_ptr<Job> job;                 ///< queued, not yet written
};

// ------------------------------------------------------------------------------------------------ file reading

namespace {

bool read_exact(int fd, void* dst, uint64_t n, uint64_t off) {
    return basalt::platform::pread_all(fd, dst, n, off);
}

// header, table and hashes of an open file; false when any check fails
bool read_index(int fd, uint64_t file_bytes, Header& h, std::vector<Section>& table, std::vector<uint64_t>& hashes,
                std::string& error) {
    Aligned buf(kAlign);
    if (!buf.p || !read_exact(fd, buf.data(), kAlign, 0)) { error = "unreadable header"; return false; }
    std::memcpy(&h, buf.data(), sizeof h);
    Header z = h;
    z.header_hash = 0;
    if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0 || h.version != kConversationFormat || h.header_bytes != kAlign ||
        conversation_store_hash(&z, sizeof z, 7) != h.header_hash) { error = "not a conversation file"; return false; }
    const bool conv = h.file_kind == kConversationFile;
    const uint64_t max_imgs = file_bytes / sizeof(ConversationImageKey);
    const uint64_t max_blocks = file_bytes / 8;
    if (h.file_bytes != file_bytes || h.n_sections == 0 || h.n_sections > 100000 || h.file_kind > kStateFile ||
        h.table_offset != kAlign || h.table_bytes != (uint64_t) h.n_sections * sizeof(Section) ||
        h.hash_offset != align_up(h.table_offset + h.table_bytes, kAlign) || h.hash_count > file_bytes / 8 ||
        (conv && (h.n_ids <= 0 || (uint64_t) h.n_ids > file_bytes / 4)) ||
        h.n_imgs < 0 || (uint64_t) h.n_imgs > max_imgs ||
        h.n_checks < 0 || (uint64_t) h.n_checks > h.n_sections ||
        h.n_kv < 0 || (uint64_t) h.n_kv > h.n_sections ||
        h.n_blocks < 0 || (uint64_t) h.n_blocks > max_blocks || h.block_cells < 0) {
        error = "inconsistent header";
        return false;
    }
    uint64_t hash_end = 0;
    if (!add_u64(h.hash_offset, h.hash_count * 8, hash_end) || hash_end > file_bytes ||
        hash_end > std::numeric_limits<uint64_t>::max() - (kAlign - 1)) {
        error = "truncated file";
        return false;
    }
    const uint64_t meta_end = align_up(hash_end, kAlign);
    if (meta_end > file_bytes) { error = "truncated file"; return false; }
    const uint64_t span = meta_end - kAlign;
    Aligned meta(span);
    if (!meta.p || !read_exact(fd, meta.data(), span, kAlign)) { error = "unreadable section table"; return false; }
    table.resize(h.n_sections);
    std::memcpy(table.data(), meta.data(), h.table_bytes);
    hashes.resize(h.hash_count);
    std::memcpy(hashes.data(), meta.data() + (h.hash_offset - kAlign), h.hash_count * 8);
    if (conversation_store_hash(table.data(), h.table_bytes, 11) != h.table_hash ||
        conversation_store_hash(hashes.data(), h.hash_count * 8, 13) != h.hashes_hash) {
        error = "section table hash mismatch";
        return false;
    }
    uint64_t at = meta_end, next_hash = 0;
    for (const Section& s : table) {
        if (s.offset % kAlign || s.offset < at || s.bytes > file_bytes || s.offset > file_bytes - s.bytes ||
            s.offset + s.bytes > std::numeric_limits<uint64_t>::max() - (kAlign - 1) ||
            s.first_hash != next_hash || blocks_of(s.bytes) > h.hash_count - next_hash) {
            error = "inconsistent section table";
            return false;
        }
        next_hash += blocks_of(s.bytes);
        at = align_up(s.offset + s.bytes, kAlign);
        if (at > file_bytes) { error = "truncated payload"; return false; }
    }
    if (next_hash != h.hash_count) { error = "inconsistent block hashes"; return false; }
    return true;
}

// an open file of a read: its descriptor and block hashes
struct Source {
    int fd = -1;
    const std::vector<uint64_t>* hashes = nullptr;
};

// One part to read: section bytes [0, need) of file `file` into `dst(offset, src, n)` (false: the copy failed),
// verified block by block.  A K/V part left in its file records where its bytes go instead: bytes
// [base, base + need) of buffer `kind` of K/V layer `layer`.
struct Part {
    size_t file = 0;
    const Section* s = nullptr;
    uint64_t need = 0;
    std::function<bool(uint64_t, const uint8_t*, uint64_t)> dst;
    size_t layer = 0;
    int kind = 0;
    uint64_t base = 0;
};

// How a read of parts ended: done; a read or a block hash failed (the file is at fault); or it stopped with the files
// as good as they were (no read buffer, a destination that refused a piece).
enum class Read { kDone, kFault, kStopped };

// Reads the parts with a few threads (each its own aligned buffer of kPiece bytes from `bufs`, allocated on first
// use and kept; one that could not be allocated is tried again on the next read), up to the first failure; a fault
// names the file it was in.
Read read_parts(const std::vector<Source>& files, const std::vector<Part>& parts, uint64_t& bytes_read,
                std::string& error, size_t& bad_file, std::vector<std::unique_ptr<Aligned>>& bufs) {
    struct Piece { const Part* part; uint64_t from, to; };   // [from, to): whole blocks of one section
    std::vector<Piece> pieces;
    for (const Part& p : parts) {
        if (p.need == 0) continue;
        const uint64_t end = std::min(p.s->bytes, blocks_of(p.need) * kBlock);
        for (uint64_t from = 0; from < end; from += kPiece) pieces.push_back({&p, from, std::min(end, from + kPiece)});
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false}, fault{false};
    std::atomic<uint64_t> got{0};
    std::mutex emu;
    const int n_threads = (int) std::min<size_t>(kReaders, std::max<size_t>(1, pieces.size()));
    while ((int) bufs.size() < n_threads) bufs.push_back(std::make_unique<Aligned>(kPiece));
    for (int t = 0; t < n_threads; ++t)
        if (!bufs[(size_t) t]->p) bufs[(size_t) t] = std::make_unique<Aligned>(kPiece);
    auto fail = [&](const char* why, size_t file) {   // `file`: at fault, SIZE_MAX when none is
        failed = true;
        if (file != SIZE_MAX) fault = true;
        std::lock_guard<std::mutex> lk(emu);
        error = why;
        bad_file = file;
    };
    auto work = [&](int t) {
        Aligned& buf = *bufs[(size_t) t];
        if (!buf.p) { fail("no read buffer", SIZE_MAX); return; }
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (failed || i >= pieces.size()) break;
            const Piece& pc = pieces[i];
            const Section& s = *pc.part->s;
            const Source& f = files[pc.part->file];
            const uint64_t n = pc.to - pc.from, len = align_up(n, kAlign);
            if (!read_exact(f.fd, buf.data(), len, s.offset + pc.from)) { fail("read failed", pc.part->file); return; }
            for (uint64_t b = 0; b < n; b += kBlock) {
                const uint64_t bn = std::min(kBlock, n - b);
                const uint64_t idx = s.first_hash + (pc.from + b) / kBlock;
                if (conversation_store_hash(buf.data() + b, bn, s.kind * 131 + s.index) != (*f.hashes)[idx]) {
                    fail("payload hash mismatch", pc.part->file);
                    return;
                }
            }
            const uint64_t want = std::min(pc.to, pc.part->need);
            if (want > pc.from && !pc.part->dst(pc.from, buf.data(), want - pc.from)) {
                fail("copy failed", SIZE_MAX);
                return;
            }
            got += len;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& t : pool) t.join();
    bytes_read += got;
    return !failed ? Read::kDone : fault ? Read::kFault : Read::kStopped;
}

// the K/V shapes a conversation file records: a layer's bytes per cell (k, v and their scales) and per pooled row
struct Rate {
    uint64_t cell[4] = {0, 0, 0, 0};
    uint64_t row = 0;
};

// Name parts: `<16 hex>-<16 hex>.bcs` a conversation, `<16 hex>-b<16 hex>.bcs` a block, `-s` a state.
enum class NameKind { kOther, kConversation, kBlock, kState };
NameKind name_kind(const std::string& name, const std::string& prefix) {
    if (name.rfind(prefix, 0) != 0) return NameKind::kOther;
    const size_t base = prefix.size();
    if (name.size() == base + 16 + 4) return NameKind::kConversation;
    if (name.size() == base + 17 + 4 && name[base] == 'b') return NameKind::kBlock;
    if (name.size() == base + 17 + 4 && name[base] == 's') return NameKind::kState;
    return NameKind::kOther;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ open and index

ConversationStore::ConversationStore() = default;

ConversationStore::~ConversationStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

bool ConversationStore::open(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error) {
    if (open_) { error = "conversation store: already open"; return false; }
    if (dir.empty() || !basalt::platform::make_dirs(dir)) {
        error = "conversation store: cannot create the directory " + dir;
        return false;
    }
    dir_ = dir;
    identity_ = identity;
    budget_ = budget;
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir_, files)) {
        error = "conversation store: cannot list " + dir;
        return false;
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.mtime < b.mtime; });
    const int64_t now = basalt::platform::file_time_now();
    const std::string prefix = hex16(identity_) + "-";
    for (const auto& f : files) {
        const std::string path = dir_ + "/" + f.name;
        if (f.name.size() > 4 && f.name.compare(f.name.size() - 4, 4, ".tmp") == 0) {
            // a write cut short an hour ago or more (a newer one may be another process's write in progress)
            if (now - f.mtime >= 3600) basalt::platform::remove_file(path);
            continue;
        }
        if (f.name.size() <= 4 || f.name.compare(f.name.size() - 4, 4, kExt) != 0) continue;
        const NameKind nk = name_kind(f.name, prefix);
        if (nk == NameKind::kBlock || nk == NameKind::kState) {   // checked when a conversation reads it
            PartFile& p = parts_[f.name];
            p.bytes = f.bytes;
            p.mtime = f.mtime;
            continue;
        }
        auto e = std::make_unique<Entry>();
        e->id = ++next_id_;
        e->name = f.name;
        e->bytes = f.bytes;
        e->used = ++clock_;
        e->mine = nk == NameKind::kConversation;
        if (e->mine) {
            std::string why;
            ReadFd rf(path);
            std::vector<uint64_t> hashes;
            bool ok = rf.fd >= 0 && read_index(rf.fd, f.bytes, e->head, e->table, hashes, why) &&
                      e->head.identity == identity_ && e->head.file_kind == kConversationFile;
            if (ok) {
                const Section* ids = nullptr;
                const Section* imgs = nullptr;
                const Section* refs = nullptr;
                for (const Section& s : e->table) {
                    if (s.kind == kIds) ids = &s;
                    if (s.kind == kImgs) imgs = &s;
                    if (s.kind == kRefs) refs = &s;
                    if (s.kind == kCheck) {
                        e->checks.push_back(s.meta[0]);
                        e->check_keys.push_back((uint64_t) s.meta[2]);
                        e->sources.push_back(s.meta[3] == ConversationCheckpoint::kPeriodic ||
                                                     s.meta[3] == ConversationCheckpoint::kRoot
                                                 ? (uint8_t) s.meta[3] : (uint8_t) ConversationCheckpoint::kTurnEnd);
                    }
                }
                ok = ids && imgs && refs && ids->bytes == (uint64_t) e->head.n_ids * 4 &&
                     imgs->bytes == (uint64_t) e->head.n_imgs * sizeof(ConversationImageKey) &&
                     refs->bytes == (uint64_t) e->head.n_blocks * 8 &&
                     (int64_t) e->checks.size() == e->head.n_checks;
                if (ok) {
                    e->ids.resize((size_t) e->head.n_ids);
                    e->imgs.resize((size_t) e->head.n_imgs);
                    e->blocks.resize((size_t) e->head.n_blocks);
                    std::vector<Part> parts(3);
                    parts[0] = {0, ids, ids->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->ids.data()) + at, p, n);
                                    return true; }};
                    parts[1] = {0, imgs, imgs->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->imgs.data()) + at, p, n);
                                    return true; }};
                    parts[2] = {0, refs, refs->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->blocks.data()) + at, p, n);
                                    return true; }};
                    uint64_t read = 0;
                    size_t bad = 0;
                    const Read end = read_parts({Source{rf.fd, &hashes}}, parts, read, why, bad, read_bufs_);
                    if (end == Read::kStopped) {   // no read buffer: the files stay, for an open that has one
                        error = "conversation store: cannot index " + dir + " (" + why + ")";
                        return false;
                    }
                    ok = end == Read::kDone;
                }
                ok = ok && key_of(e->ids, e->imgs, e->head.cvec != 0) == e->head.key;
                for (int64_t c : e->checks) ok = ok && c > 0 && c <= e->head.n_ids;
            }
            if (!ok) {   // fail closed: a file of this identity that does not check out is removed
                basalt::log::warn("basalt serve", "conversation cache: %s dropped (%s)", f.name.c_str(),
                                  why.empty() ? "its tokens do not match its key" : why.c_str());
                rf.close();
                basalt::platform::remove_file(path);
                ++stats_.dropped;
                continue;
            }
            e->key = e->head.key;
            e->cvec = e->head.cvec != 0;
            for (uint64_t k : e->blocks) e->refs.push_back(part_name(identity_, 'b', k));
            for (uint64_t k : e->check_keys) e->refs.push_back(part_name(identity_, 's', k));
        }
        entries_.push_back(std::move(e));
    }
    // a conversation whose block or state files are gone is gone too; the rest count their parts
    for (size_t i = 0; i < entries_.size();) {
        Entry& e = *entries_[i];
        bool whole = true;
        for (const auto& r : e.refs) whole = whole && parts_.count(r) != 0;
        if (!whole) {
            basalt::log::warn("basalt serve", "conversation cache: %s dropped (a block or state file is missing)",
                              e.name.c_str());
            basalt::platform::remove_file(dir_ + "/" + e.name);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            ++stats_.dropped;
            continue;
        }
        for (const auto& r : e.refs) ++parts_[r].refs;
        ++i;
    }
    open_ = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        gc_locked(kOrphanAge);
        evict_locked();
    }
    thread_ = std::thread([this] { writer(); });
    return true;
}

// ------------------------------------------------------------------------------------------------ matching

void ConversationStore::each_live_ids(bool cvec, const std::function<void(const std::vector<int32_t>&)>& f) const {
    if (!open_) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_)
        if (e->mine && e->cvec == cvec && e->imgs.empty() && !e->ids.empty()) f(e->ids);
}

ConversationStore::Match ConversationStore::best(const int32_t* prompt, size_t n,
                                                 const std::vector<ConversationImageKey>& images, bool cvec) const {
    Match best;
    if (!open_ || n < 2) return best;
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t best_used = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& e = *entries_[i];
        if (!e.mine || e.cvec != cvec || e.ids.empty()) continue;
        // the common prefix, in bulk first
        const size_t lim = std::min(e.ids.size(), n - 1);
        size_t common = 0;
        constexpr size_t kChunk = 4096;
        while (common + kChunk <= lim && std::memcmp(e.ids.data() + common, prompt + common, kChunk * 4) == 0) common += kChunk;
        while (common < lim && e.ids[common] == prompt[common]) ++common;
        auto usable = [&](int64_t len) {
            if (len <= 0 || (size_t) len > common) return false;
            // the pictures below `len` must be the same ones at the same places
            size_t j = 0;
            for (const auto& im : images) {
                if (im.start >= len) continue;
                if (j == e.imgs.size() || !(e.imgs[j++] == im)) return false;
            }
            return j == count_imgs_below(e.imgs, len);
        };
        auto consider = [&](int64_t len) {
            if (usable(len) && (len > best.tokens || (len == best.tokens && e.used > best_used))) {
                best = {i, len, e.id};
                best_used = e.used;
            }
        };
        consider((int64_t) e.ids.size());
        for (int64_t c : e.checks) consider(c);
    }
    return best;
}

bool ConversationStore::holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                              bool cvec) const {
    if (!open_) return false;
    const uint64_t key = key_of(ids, images, cvec);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_)
        if (e->mine && e->key == key && e->ids == ids && e->imgs == images && e->cvec == cvec) return true;
    return false;
}

// ------------------------------------------------------------------------------------------------ loading

namespace {

// What a cut at `tokens` reads: the state there (a checkpoint's ordinal, else -1: the stored live state), the
// K/V up to it and the chain's root (the shortest checkpoint, the end of the system prompt in practice: a new chat or
// an edited history goes on from it).  The checkpoints between stay on disk for the prompts that match them.
struct Cut {
    int live = -1;
    int root = -1;
};

Cut plan_cut(const std::vector<int64_t>& checks, int64_t tokens) {
    Cut c;
    for (size_t j = 0; j < checks.size(); ++j)
        if (checks[j] == tokens) c.live = (int) j;
    int64_t shortest = tokens;
    for (size_t j = 0; j < checks.size(); ++j)
        if (checks[j] < shortest) { shortest = checks[j]; c.root = (int) j; }
    return c;
}

// bytes of a K/V buffer for `cells` cells (data and scales scale with the cells; pooled rows with the stored row width)
uint64_t kv_part_bytes(uint32_t kind, uint64_t stored, int64_t stored_cells, int64_t stored_rows, int64_t cells,
                       int64_t rows) {
    if (kind == kPooled) return stored_rows > 0 && rows > 0 ? stored / (uint64_t) stored_rows * (uint64_t) rows : 0;
    if (stored_cells <= 0) return 0;
    return stored / (uint64_t) stored_cells * (uint64_t) cells;
}

}  // namespace

ConversationStore::Entry* ConversationStore::find_entry_locked(const Match& m) const {
    if (m.entry_id == 0) return nullptr;
    if (m.index < entries_.size() && entries_[m.index]->id == m.entry_id) return entries_[m.index].get();
    for (const auto& e : entries_)
        if (e->id == m.entry_id) return e.get();
    return nullptr;
}

void ConversationStore::touch(const Match& m) {
    std::lock_guard<std::mutex> lk(mu_);
    if (Entry* e = find_entry_locked(m)) e->used = ++clock_;
}

uint64_t ConversationStore::load_bytes(const Match& m, bool kv) const {
    if (m.tokens <= 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    const Entry* ep = find_entry_locked(m);
    if (ep == nullptr) return 0;
    const Entry& e = *ep;
    uint64_t n = (uint64_t) m.tokens * 4 * 3, state = 0;
    if (e.job) {
        if (kv) return e.job->image.bytes();   // an upper bound for a copy out of the queue
        state = state_size(e.job->image.live);
        for (const auto& c : e.job->image.checkpoints) state = std::max(state, state_size(c));
        return n + state * 3;   // its K/V stays in the queued image
    }
    for (const Section& s : e.table) {
        if (s.kind >= kGdn && s.kind <= kBlockPos && s.index == kLive) state += s.bytes;
        if (kv && s.kind == kKvRate) {   // the cells up to the match, at most the stored ones
            if (s.meta[0] < 0 || s.meta[1] < 0 || s.meta[2] < 0 || s.meta[3] < 0 || s.meta[4] < 0 || s.meta[5] < 0)
                continue;
            const int64_t limit = m.tokens <= std::numeric_limits<int64_t>::max() - 4
                                      ? m.tokens + 4
                                      : std::numeric_limits<int64_t>::max();
            const int64_t cells = std::max<int64_t>(0, std::min<int64_t>(limit, s.meta[5]));
            const uint64_t per_cell = (uint64_t) s.meta[0] + (uint64_t) s.meta[1] + (uint64_t) s.meta[2] + (uint64_t) s.meta[3];
            n += per_cell * (uint64_t) cells +
                 (uint64_t) s.meta[4] * (uint64_t) (cells / std::max<int64_t>(1, row_cells_) + 1);
        }
    }
    if (state == 0)   // stored as of a checkpoint: its state file's size
        for (uint64_t k : e.check_keys) {
            auto it = parts_.find(part_name(identity_, 's', k));
            if (it != parts_.end()) state = std::max(state, it->second.bytes);
        }
    // the state at the match, once more as its checkpoint, and the root; K/V left in its files passes through the
    // read buffers
    return n + state * 3 + (kv ? 0 : (uint64_t) kReaders * kPiece);
}

namespace {

// a file of a read, checked: its descriptor, header, section table and block hashes
struct Opened {
    std::string name;
    std::unique_ptr<ReadFd> rf;
    Header h{};
    std::vector<Section> tab;
    std::vector<uint64_t> hashes;
};

using KvSizes = std::vector<std::array<uint64_t, 5>>;

uint64_t kv_size(const KvSizes& sizes, size_t layer, int part) {
    return layer < sizes.size() && part >= 0 && part < 5 ? sizes[layer][(size_t) part] : 0;
}

}  // namespace

// The K/V of a read left in its files: they stay open, and the parts point into their tables, until it is read.
class ConversationStore::KvFileRead final : public ConversationKvRead {
public:
    KvFileRead(ConversationStore& store, std::string name, uint64_t entry_id, std::vector<Opened>&& opened,
               std::vector<Part>&& parts, KvSizes&& sizes)
        : store_(store), name_(std::move(name)), entry_id_(entry_id), opened_(std::move(opened)),
          parts_(std::move(parts)), sizes_(std::move(sizes)) {
        std::lock_guard<std::mutex> lk(store_.mu_);
        for (const auto& f : opened_) ++store_.reading_[f.name];
    }
    ~KvFileRead() override { release(); }
    size_t layers() const override { return sizes_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return kv_size(sizes_, layer, part); }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        if (released_) { error = "conversation store: the K/V was read already"; return false; }
        for (Part& p : parts_)
            p.dst = [&sink, layer = p.layer, kind = p.kind, base = p.base](uint64_t o, const uint8_t* src, uint64_t n) {
                return sink(layer, kind, base + o, src, n);
            };
        std::vector<Source> sources;
        for (const auto& f : opened_) sources.push_back({f.rf->fd, &f.hashes});
        uint64_t got = 0;
        size_t bad = SIZE_MAX;
        std::string why;
        const Read end = read_parts(sources, parts_, got, why, bad, store_.read_bufs_);
        release();
        if (end != Read::kDone) {
            error = "conversation store: " + name_ + ": " + why;
            const std::string part = bad > 0 && bad < opened_.size() ? opened_[bad].name : "";
            if (end == Read::kFault) store_.drop_read(name_, entry_id_, part, error);
            return false;
        }
        for (const auto& f : opened_) basalt::platform::touch_file(store_.dir_ + "/" + f.name);
        std::lock_guard<std::mutex> lk(store_.mu_);
        store_.stats_.read_bytes += got;
        return true;
    }

private:
    // closes the files; a removal that waited for them happens now
    void release() {
        if (released_) return;
        released_ = true;
        for (auto& f : opened_) f.rf->close();
        std::lock_guard<std::mutex> lk(store_.mu_);
        for (const auto& f : opened_) {
            auto it = store_.reading_.find(f.name);
            if (it != store_.reading_.end() && --it->second <= 0) store_.reading_.erase(it);
        }
        try {   // (run from the destructor as well: a failed allocation leaves the files to a later pass)
            store_.unlink_unread_locked();
            // the block and state files that waited for it too, once no write is queued or in progress
            if (store_.queue_.empty() && !store_.busy_) store_.gc_locked(0);
        } catch (const std::bad_alloc&) {
        }
    }

    ConversationStore& store_;
    std::string name_;
    uint64_t entry_id_;
    std::vector<Opened> opened_;
    std::vector<Part> parts_;
    KvSizes sizes_;
    bool released_ = false;
};

// The K/V of a read out of the write queue: the image stays in RAM, held here, until it is read.
class ConversationStore::KvQueuedRead final : public ConversationKvRead {
public:
    KvQueuedRead(std::shared_ptr<Job> job, KvSizes&& sizes) : job_(std::move(job)), sizes_(std::move(sizes)) {}
    size_t layers() const override { return sizes_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return kv_size(sizes_, layer, part); }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        const auto& kv = job_->image.kv;
        for (size_t i = 0; i < sizes_.size(); ++i) {
            const ConversationBuffer* from[5] = {&kv[i].k, &kv[i].v, &kv[i].k_scale, &kv[i].v_scale, &kv[i].pooled};
            for (int b = 0; b < 5; ++b)
                if (!from[b]->visit(0, sizes_[i][(size_t) b], [&](const uint8_t* p, size_t n, size_t at) {
                        return sink(i, b, at, p, n);
                    })) {
                    error = "conversation store: copying the K/V out of the write queue failed";
                    return false;
                }
        }
        return true;
    }

private:
    std::shared_ptr<Job> job_;
    KvSizes sizes_;
};

// A read of `name` (the entry of `entry_id`) failed a check: the entry goes, with the block or state file `part`
// that did not check out and every conversation on disk that refers to it.  A later entry of the same name is not
// the one read, and stays unless it refers to `part`; the file goes even when the entry read has left the index
// since.
void ConversationStore::drop_read(const std::string& name, uint64_t entry_id, const std::string& part,
                                  std::string& error) {
    if (!part.empty()) error += " (" + part + ")";
    std::lock_guard<std::mutex> lk(mu_);
    if (!part.empty()) {
        basalt::platform::remove_file(dir_ + "/" + part);
        parts_.erase(part);
    }
    bool dropped_self = false;
    for (size_t i = 0; i < entries_.size();) {
        const Entry& e = *entries_[i];
        const bool is_self = e.name == name && e.id == entry_id && !e.job;
        const bool uses_bad = !part.empty() && !e.job && std::find(e.refs.begin(), e.refs.end(), part) != e.refs.end();
        if (is_self || uses_bad) {
            dropped_self = dropped_self || is_self;
            drop_locked(i);
            ++stats_.dropped;
            continue;
        }
        ++i;
    }
    if (!dropped_self) ++stats_.dropped;
    gc_locked(0);
}

bool ConversationStore::load(const Match& m, SavedConversation& out, std::string& error,
                             std::unique_ptr<ConversationKvRead>* kv_read) {
    std::shared_lock<std::shared_mutex> publication(publish_mu_);   // the files are the indexed ones while they open
    std::shared_ptr<Job> job;
    std::string name;
    uint64_t entry_id = 0;
    Header head{};
    std::vector<Section> table;
    std::vector<int32_t> all_ids, ids;
    std::vector<ConversationImageKey> all_imgs, imgs;
    std::vector<int64_t> checks;
    std::vector<uint64_t> check_keys, blocks;
    std::vector<uint8_t> kinds;
    {
        std::lock_guard<std::mutex> lk(mu_);
        Entry* ep = m.tokens > 0 ? find_entry_locked(m) : nullptr;
        if (ep == nullptr) { error = "conversation store: no such entry"; return false; }
        Entry& e = *ep;
        e.used = ++clock_;
        job = e.job;
        name = e.name;
        entry_id = e.id;
        head = e.head;
        table = e.table;
        all_ids = e.ids;
        all_imgs = e.imgs;
        checks = e.checks;
        check_keys = e.check_keys;
        kinds = e.sources;
        blocks = e.blocks;
    }
    ids.assign(all_ids.begin(), all_ids.begin() + std::min<size_t>(all_ids.size(), (size_t) m.tokens));
    imgs = imgs_below(all_imgs, m.tokens);
    const int64_t P = m.tokens;
    if ((size_t) P != ids.size()) { error = "conversation store: the match is longer than the image"; return false; }
    SavedConversation img;
    img.live.ids = ids;
    img.live.imgs = imgs;
    if (job) {
        // still queued: the parts come out of the image in RAM (the writer only reads it too)
        const SavedConversation& src = job->image;
        KvSizes sizes;
        const int64_t n_ids = (int64_t) src.live.ids.size();
        std::vector<int64_t> lens;
        for (const auto& c : src.checkpoints) lens.push_back((int64_t) c.ids.size());
        const Cut cut = plan_cut(lens, P);
        if (P != n_ids && cut.live < 0) { error = "conversation store: no state at the match"; return false; }
        const ConversationCheckpoint& state = cut.live < 0 ? src.live : src.checkpoints[(size_t) cut.live];
        auto copy_state = [&](const ConversationCheckpoint& from, ConversationCheckpoint& to) {
            to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
        };
        copy_state(state, img.live);
        img.geometry = src.geometry;
        img.layer_lo = src.layer_lo;
        img.layer_hi = src.layer_hi;
        img.cvec = src.cvec;
        if (cut.root >= 0) {
            ConversationCheckpoint root = src.checkpoints[(size_t) cut.root];
            root.used = 0;
            img.checkpoints.push_back(std::move(root));
        }
        if (cut.live >= 0) {
            ConversationCheckpoint at;
            at.ids = img.live.ids;
            at.imgs = img.live.imgs;
            at.source = state.source;
            copy_state(state, at);
            img.checkpoints.push_back(std::move(at));
        }
        const int64_t ib = std::max<int64_t>(1, row_cells_);
        for (const ConversationKv& kv : src.kv) {
            ConversationKv k;
            k.format = kv.format; k.heads = kv.heads; k.head_dim = kv.head_dim; k.page_size = kv.page_size;
            k.idx_dim = kv.idx_dim;
            k.held_from = kv.held_from;
            if (kv.page_size > 0 && P > std::numeric_limits<int64_t>::max() - (kv.page_size - 1)) {
                error = "conversation store: K/V cell count overflows";
                return false;
            }
            k.cells = kv.page_size > 0 ? (P + kv.page_size - 1) / kv.page_size * kv.page_size : 0;
            k.pooled_rows = kv.pooled_rows > 0 ? P / ib + 1 : 0;
            const ConversationBuffer* from[5] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            sizes.emplace_back();
            for (int b = 0; b < 5; ++b) {
                const uint64_t n = kv_part_bytes((uint32_t) (kK + b), from[b]->size(), kv.cells, kv.pooled_rows,
                                                 k.cells, k.pooled_rows);
                if (n > from[b]->size()) { error = "conversation store: K/V shorter than the match"; return false; }
                sizes.back()[(size_t) b] = n;
                if (kv_read) continue;
                to[b]->resize_for_overwrite(n);
                to[b]->visit(0, n, [&](uint8_t* p, size_t c, size_t at) { return from[b]->read(p, at, c); });
            }
            img.kv.push_back(std::move(k));
        }
        if (kv_read) *kv_read = std::make_unique<KvQueuedRead>(job, std::move(sizes));
        out = std::move(img);
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.restored;
        return true;
    }
    // the files of the read: the conversation's, then each block and state file it needs
    std::vector<Opened> opened;
    opened.reserve(3 + blocks.size());   // no reallocation: parts point into the tables
    auto fail = [&](const std::string& why, size_t bad) {
        for (auto& f : opened) f.rf->close();
        error = "conversation store: " + name + ": " + why;
        drop_read(name, entry_id, bad > 0 && bad < opened.size() ? opened[bad].name : "", error);
        return false;
    };
    auto open_file = [&](const std::string& fname, uint32_t kind, uint64_t key) -> bool {
        Opened f;
        f.name = fname;
        const std::string path = dir_ + "/" + fname;
        f.rf = std::make_unique<ReadFd>(path);
        uint64_t file_bytes = 0;
        std::string why;
        const bool ok = f.rf->fd >= 0 && basalt::platform::file_size(path, file_bytes) &&
                        read_index(f.rf->fd, file_bytes, f.h, f.tab, f.hashes, why) && f.h.identity == identity_ &&
                        f.h.file_kind == kind && f.h.key == key;
        opened.push_back(std::move(f));
        if (!ok) error = why.empty() ? "a file of the read does not check out" : why;
        return ok;
    };
    if (!open_file(name, kConversationFile, head.key)) return fail(error, SIZE_MAX);
    const Header h = opened[0].h;
    if (std::memcmp(&h, &head, sizeof h) != 0) return fail("changed on disk", SIZE_MAX);
    const Cut cut = plan_cut(checks, P);
    if (P != h.n_ids && cut.live < 0) return fail("no state at the match", SIZE_MAX);
    std::copy(std::begin(h.geometry), std::end(h.geometry), img.geometry.begin());
    img.layer_lo = h.layer_lo;
    img.layer_hi = h.layer_hi;
    img.cvec = h.cvec != 0;
    const bool cvec = h.cvec != 0;
    // a block or state file checks out against the token prefix it belongs to as well as its bytes
    auto open_part = [&](char kind, uint64_t key, int64_t prefix_tokens, int64_t position) -> bool {
        if (!open_file(part_name(identity_, kind, key), kind == 'b' ? kBlockFile : kStateFile, key)) return false;
        const Opened& f = opened.back();
        const uint64_t prefix = key_of(all_ids.data(), (size_t) prefix_tokens, all_imgs, cvec);
        if (f.h.prefix_key != prefix || f.h.position != position ||
            content_key(f.tab, f.hashes, prefix) != key) {
            error = "its bytes or its tokens do not match its key";
            return false;
        }
        return true;
    };
    // the root, and the state at the match: the live one, and a checkpoint of the chain too
    ConversationCheckpoint root, at;
    if (cut.root >= 0) {
        root.ids.assign(ids.begin(), ids.begin() + checks[(size_t) cut.root]);
        root.imgs = imgs_below(imgs, checks[(size_t) cut.root]);
    }
    std::vector<Part> parts;
    auto state_field = [](ConversationCheckpoint& c, uint32_t kind) -> CheckpointBytes& {
        switch (kind) {
            case kGdn: return c.state_a;
            case kPle: return c.state_b;
            case kTails: return c.state_c;
            case kDead: return c.state_d;
            default: return c.state_e;
        }
    };
    auto read_state = [&](size_t file, uint32_t index, ConversationCheckpoint& c) -> bool {
        uint8_t seen = 0;
        for (const Section& s : opened[file].tab) {
            if (s.kind < kGdn || s.kind > kBlockPos || s.index != index) continue;
            const uint8_t bit = (uint8_t) (1u << (s.kind - kGdn));
            if (seen & bit) return false;
            seen |= bit;
            CheckpointBytes& d = state_field(c, s.kind);
            d.resize(s.bytes);
            parts.push_back({file, &s, s.bytes, [&d](uint64_t o, const uint8_t* p, uint64_t n) {
                                 std::memcpy(d.data() + o, p, n);
                                 return true;
                             }});
        }
        return true;
    };
    if (cut.live < 0) {
        bool live = false;
        for (const Section& s : opened[0].tab) live = live || (s.kind >= kGdn && s.kind <= kBlockPos && s.index == kLive);
        if (!live) return fail("no state at the match", SIZE_MAX);
        if (!read_state(0, kLive, img.live)) return fail("duplicate state section", SIZE_MAX);
    }
    else {
        if (!open_part('s', check_keys[(size_t) cut.live], checks[(size_t) cut.live], checks[(size_t) cut.live]))
            return fail(error, opened.size() - 1);
        if (!read_state(opened.size() - 1, 0, img.live)) return fail("duplicate state section", opened.size() - 1);
    }
    if (cut.root >= 0) {
        if (!open_part('s', check_keys[(size_t) cut.root], checks[(size_t) cut.root], checks[(size_t) cut.root]))
            return fail(error, opened.size() - 1);
        if (!read_state(opened.size() - 1, 0, root)) return fail("duplicate state section", opened.size() - 1);
    }
    // the K/V: each layer's shapes and rates, then its bytes from the blocks below the tail and from the tail
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    const int64_t B = h.block_cells;
    if (h.n_blocks > 0) {
        if (B <= 0) return fail("blocks of no size", SIZE_MAX);
        if (B % ib != 0 || (int64_t) blocks.size() != h.n_blocks) return fail("inconsistent blocks", SIZE_MAX);
        if (h.n_blocks > std::numeric_limits<int64_t>::max() / B) return fail("inconsistent blocks", SIZE_MAX);
    }
    const int64_t tail_from = h.n_blocks > 0 ? h.n_blocks * B : 0;
    if (tail_from > h.n_ids || (size_t) h.n_ids != all_ids.size()) return fail("inconsistent blocks", SIZE_MAX);
    img.kv.resize((size_t) h.n_kv);
    std::vector<int64_t> kv_cells((size_t) h.n_kv, -1), kv_rows((size_t) h.n_kv, -1);
    std::vector<Rate> rates((size_t) h.n_kv);
    std::vector<uint8_t> rated((size_t) h.n_kv, 0);
    for (const Section& s : opened[0].tab) {
        if (s.kind == kKvHead) {
            if (s.index >= (uint32_t) h.n_kv) return fail("a K/V layer out of range", SIZE_MAX);
            ConversationKv& k = img.kv[s.index];
            k.format = (int) s.meta[0];
            k.heads = s.meta[2]; k.head_dim = s.meta[3]; k.page_size = s.meta[4]; k.idx_dim = s.meta[6];
            kv_cells[s.index] = s.meta[1];
            kv_rows[s.index] = s.meta[5];
            if (k.page_size <= 0 || s.meta[1] < tail_from || s.meta[5] < 0 || k.idx_dim < 0 || s.meta[7] < 0 ||
                P > std::numeric_limits<int64_t>::max() - (k.page_size - 1)) {
                return fail("bad K/V extents", SIZE_MAX);
            }
            k.held_from = s.meta[7] - 1;
            k.cells = (P + k.page_size - 1) / k.page_size * k.page_size;
            k.pooled_rows = s.meta[5] > 0 ? P / ib + 1 : 0;
            if (k.cells > s.meta[1] || k.pooled_rows > s.meta[5]) return fail("K/V shorter than the match", SIZE_MAX);
        } else if (s.kind == kKvRate) {
            if (s.index >= (uint32_t) h.n_kv) return fail("a K/V layer out of range", SIZE_MAX);
            if (s.meta[0] < 0 || s.meta[1] < 0 || s.meta[2] < 0 || s.meta[3] < 0 || s.meta[4] < 0)
                return fail("bad K/V rates", SIZE_MAX);
            Rate& r = rates[s.index];
            for (int b = 0; b < 4; ++b) r.cell[b] = (uint64_t) s.meta[b];
            r.row = (uint64_t) s.meta[4];
            rated[s.index] = 1;
        }
    }
    for (int64_t i = 0; i < h.n_kv; ++i)
        if (kv_cells[(size_t) i] < 0 || !rated[(size_t) i]) return fail("a K/V layer without its shapes", SIZE_MAX);
    // Compute destination buffer sizes and validate every block/tail section before allocating K/V buffers (none are
    // allocated when the K/V stays in its files).
    std::vector<std::array<ConversationBuffer*, 5>> dsts((size_t) h.n_kv);
    std::vector<std::array<uint64_t, 5>> want_bytes((size_t) h.n_kv);
    std::vector<std::array<uint64_t, 5>> covered_bytes((size_t) h.n_kv);
    for (int64_t i = 0; i < h.n_kv; ++i) {
        ConversationKv& k = img.kv[(size_t) i];
        const Rate& r = rates[(size_t) i];
        dsts[(size_t) i] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        covered_bytes[(size_t) i] = {0, 0, 0, 0, 0};
        for (int b = 0; b < 4; ++b) {
            if (!mul_u64(r.cell[b], (uint64_t) k.cells, want_bytes[(size_t) i][(size_t) b]))
                return fail("K/V size overflows", SIZE_MAX);
        }
        if (!mul_u64(r.row, (uint64_t) k.pooled_rows, want_bytes[(size_t) i][4]))
            return fail("K/V size overflows", SIZE_MAX);
    }
    std::vector<Part> kv_parts;
    // `kind`'s bytes of layer `i` in [from_unit, to_unit) (cells, or pooled rows) of the destination: the start of a
    // section of `file` that begins at unit `from_unit`
    auto take = [&](size_t file, const Section& s, int64_t i, int kind, int64_t from_unit, int64_t to_unit) -> bool {
        const Rate& r = rates[(size_t) i];
        const uint64_t unit = kind < 4 ? r.cell[kind] : r.row;
        if (to_unit <= from_unit || unit == 0) return true;
        uint64_t need = 0, base = 0;
        if (!mul_u64((uint64_t) (to_unit - from_unit), unit, need) ||
            !mul_u64((uint64_t) from_unit, unit, base) || need > s.bytes) {
            return false;
        }
        const uint64_t total = want_bytes[(size_t) i][(size_t) kind];
        if (base > total || need > total - base) return false;
        uint64_t next_covered = 0;
        if (!add_u64(covered_bytes[(size_t) i][(size_t) kind], need, next_covered) || next_covered > total) return false;
        covered_bytes[(size_t) i][(size_t) kind] = next_covered;
        ConversationBuffer* d = dsts[(size_t) i][(size_t) kind];
        if (kv_read) {
            kv_parts.push_back({file, &s, need, nullptr, (size_t) i, kind, base});
            return true;
        }
        parts.push_back({file, &s, need, [d, base](uint64_t o, const uint8_t* p, uint64_t c) {
                             return d->visit(base + o, c, [&](uint8_t* q, size_t m2, size_t at) {
                                 std::memcpy(q, p + (at - base - o), m2);
                                 return true;
                             });
                         }});
        return true;
    };
    for (int64_t b = 0; b < h.n_blocks; ++b) {
        // whether the match reaches into this block (cells, or the pooled row past the last whole one)
        const int64_t c0 = b * B;
        bool needed = false;
        for (int64_t i = 0; i < h.n_kv; ++i) {
            const ConversationKv& k = img.kv[(size_t) i];
            needed = needed || c0 < k.cells || (k.pooled_rows > 0 && c0 / ib < k.pooled_rows);
        }
        if (!needed) break;
        if (!open_part('b', blocks[(size_t) b], (b + 1) * B, b)) return fail(error, opened.size() - 1);
        const size_t file = opened.size() - 1;
        const Opened& f = opened[file];
        if (f.h.n_kv != h.n_kv || f.h.block_cells != B) return fail("a block of another shape", file);
        std::vector<uint8_t> seen_block((size_t) h.n_kv, 0);
        for (const Section& s : f.tab) {
            if (s.kind < kK || s.kind > kPooled || s.index >= (uint32_t) h.n_kv) return fail("a block of another shape", file);
            const int64_t i = s.index;
            const int kind = (int) (s.kind - kK);
            const uint8_t bit = (uint8_t) (1u << kind);
            if (seen_block[(size_t) i] & bit) return fail("a block of another shape", file);
            seen_block[(size_t) i] |= bit;
            const ConversationKv& k = img.kv[(size_t) i];
            const Rate& r = rates[(size_t) i];
            uint64_t expect = 0;
            const bool expect_ok = kind < 4 ? mul_u64(r.cell[kind], (uint64_t) B, expect)
                                            : mul_u64(r.row, (uint64_t) (B / ib), expect);
            const bool ok = expect_ok && s.bytes == expect &&
                            (kind < 4 ? take(file, s, i, kind, c0, std::min<int64_t>(k.cells, c0 + B))
                                      : take(file, s, i, kind, c0 / ib, std::min<int64_t>(k.pooled_rows, (c0 + B) / ib)));
            if (!ok) return fail("a block of another shape", file);
        }
    }
    std::vector<uint8_t> seen_tail((size_t) h.n_kv, 0);
    for (const Section& s : opened[0].tab) {
        if (s.kind < kK || s.kind > kPooled) continue;
        if (s.index >= (uint32_t) h.n_kv) return fail("K/V data before its layer", SIZE_MAX);
        const int64_t i = s.index;
        const int kind = (int) (s.kind - kK);
        const uint8_t bit = (uint8_t) (1u << kind);
        if (seen_tail[(size_t) i] & bit) return fail("K/V sizes do not line up", SIZE_MAX);
        seen_tail[(size_t) i] |= bit;
        const ConversationKv& k = img.kv[(size_t) i];
        const bool ok = kind < 4 ? take(0, s, i, kind, tail_from, k.cells) : take(0, s, i, kind, tail_from / ib, k.pooled_rows);
        if (!ok) return fail("K/V sizes do not line up", SIZE_MAX);
    }
    for (int64_t i = 0; i < h.n_kv; ++i)
        for (int kind = 0; kind < 5; ++kind)
            if (covered_bytes[(size_t) i][(size_t) kind] != want_bytes[(size_t) i][(size_t) kind])
                return fail("K/V sections do not cover the match", SIZE_MAX);
    if (!kv_read)
        for (int64_t i = 0; i < h.n_kv; ++i)
            for (int kind = 0; kind < 5; ++kind)
                dsts[(size_t) i][(size_t) kind]->resize_for_overwrite(want_bytes[(size_t) i][(size_t) kind]);
    uint64_t read = 0;
    size_t bad = SIZE_MAX;
    std::vector<Source> sources;
    for (const auto& f : opened) sources.push_back({f.rf->fd, &f.hashes});
    const Read end = read_parts(sources, parts, read, error, bad, read_bufs_);
    if (end == Read::kStopped) {   // no read buffer: the files are as good as they were and stay
        for (auto& f : opened) f.rf->close();
        error = "conversation store: " + name + ": " + error;
        return false;
    }
    if (end != Read::kDone) return fail(error, bad);
    auto source_of = [&](int j) {
        return j >= 0 && (size_t) j < kinds.size() ? (ConversationCheckpoint::Source) kinds[(size_t) j]
                                                      : ConversationCheckpoint::kTurnEnd;
    };
    root.source = source_of(cut.root);
    at.source = source_of(cut.live);
    if (cut.root >= 0) img.checkpoints.push_back(std::move(root));
    if (cut.live >= 0) {
        at.ids = img.live.ids;
        at.imgs = img.live.imgs;
        at.state_a = img.live.state_a; at.state_b = img.live.state_b; at.state_c = img.live.state_c; at.state_d = img.live.state_d;
        at.state_e = img.live.state_e;
        img.checkpoints.push_back(std::move(at));
    }
    out = std::move(img);
    if (kv_read) {
        *kv_read = std::make_unique<KvFileRead>(*this, name, entry_id, std::move(opened), std::move(kv_parts),
                                                std::move(want_bytes));
    } else {
        for (auto& f : opened) {
            f.rf->close();
            basalt::platform::touch_file(dir_ + "/" + f.name);
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.restored;
    if (kv_read && *kv_read) ++stats_.kv_in_files;   // its K/V came to no image: a ConversationKvRead hands it over
    stats_.read_bytes += read;
    return true;
}

// ------------------------------------------------------------------------------------------------ writing

namespace {

using Checks = std::vector<const ConversationCheckpoint*>;

// The disk keeps a chat's root and the states of its last kTurnStates turn ends; the other checkpoints (a stride inside
// a long prompt, older turn ends) live in RAM only, and a cut at one goes back to the nearest stored state before it.
// The indices of the kept ones, in their order.
std::vector<size_t> stored_checkpoints(const Checks& v) {
    std::vector<size_t> turns;
    for (size_t j = 0; j < v.size(); ++j)
        if (v[j]->source == ConversationCheckpoint::kTurnEnd) turns.push_back(j);
    std::sort(turns.begin(), turns.end(), [&](size_t a, size_t b) { return v[a]->ids.size() > v[b]->ids.size(); });
    if (turns.size() > (size_t) kTurnStates) turns.resize((size_t) kTurnStates);
    std::vector<size_t> kept;
    for (size_t j = 0; j < v.size(); ++j)
        if (v[j]->source == ConversationCheckpoint::kRoot || std::find(turns.begin(), turns.end(), j) != turns.end())
            kept.push_back(j);
    return kept;
}

Checks refs_of(const std::vector<ConversationCheckpoint>& v) {
    Checks r;
    for (const auto& c : v) r.push_back(&c);
    return r;
}

// Whether a conversation can be stored: live tokens, and checkpoints that are prefixes of them with their pictures.
bool storable(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, const Checks& checks) {
    if (ids.empty()) return false;
    for (const ConversationCheckpoint* c : checks)
        if (c->ids.size() > ids.size() || !std::equal(c->ids.begin(), c->ids.end(), ids.begin()) ||
            c->imgs != imgs_below(imgs, (int64_t) c->ids.size()) || !c->stage_parts.empty())
            return false;
    return true;
}

// The live end a reply past the last checkpoint: stored as of that checkpoint (the next turn goes on from there; a
// reply sent back as it was is read again), whose state file then stands in for the live state.  The tokens it is
// stored with, or 0 when the live end is stored.
size_t stored_end(const std::vector<int32_t>& ids, const Checks& checks) {
    size_t deepest = 0;
    for (const ConversationCheckpoint* c : checks) deepest = std::max(deepest, c->ids.size());
    return deepest >= 2 && deepest < ids.size() && ids.size() - deepest <= (size_t) kLiveSlack ? deepest : 0;
}

}  // namespace

// The entry of a conversation of `bytes`, not indexed yet: what its indexing allocates, allocated.
std::unique_ptr<ConversationStore::Entry> ConversationStore::entry_of(const ConversationSource& c, uint64_t bytes) const {
    auto e = std::make_unique<Entry>();
    e->key = key_of(*c.ids, *c.imgs, c.cvec);
    e->name = conversation_name(identity_, e->key);
    e->bytes = bytes;
    e->cvec = c.cvec;
    e->ids = *c.ids;
    e->imgs = *c.imgs;
    for (const ConversationCheckpoint* k : c.checkpoints) {
        e->checks.push_back((int64_t) k->ids.size());
        e->sources.push_back((uint8_t) k->source);
    }
    return e;
}

// The entries `e` takes the place of: its own earlier copy and the same conversation a turn back.
std::vector<const ConversationStore::Entry*> ConversationStore::superseded_locked(const Entry& e) const {
    // the same conversation a turn back: its deepest checkpoint is one this chain holds
    auto held = [&](const std::vector<int32_t>& eids, int64_t len) {
        if ((size_t) len > e.ids.size() || std::memcmp(eids.data(), e.ids.data(), (size_t) len * 4) != 0) return false;
        if ((size_t) len == e.ids.size()) return true;
        return std::find(e.checks.begin(), e.checks.end(), len) != e.checks.end();
    };
    std::vector<const Entry*> out;
    for (const auto& p : entries_) {
        const Entry& old = *p;
        int64_t deepest = 0;
        for (int64_t k : old.checks) deepest = std::max(deepest, k);
        const bool same = old.mine && old.key == e.key;
        const bool superseded = old.mine && old.cvec == e.cvec && deepest > 0 && held(old.ids, deepest) &&
                                imgs_below(old.imgs, deepest) == imgs_below(e.imgs, deepest);
        if (same || superseded) out.push_back(&old);
    }
    return out;
}

// Indexes `e`.  With room for one more entry reserved, nothing here allocates.
ConversationStore::Entry& ConversationStore::place_locked(std::unique_ptr<Entry> e) {
    ++revision_;
    e->used = ++clock_;
    e->id = ++next_id_;
    entries_.push_back(std::move(e));
    return *entries_.back();
}

// What `e` superseded leaves the index: its own earlier copy first (`own_file`: the file of its name is `e`'s already
// and stays), then the same conversation a turn back (its block and state files stay while `e` uses them).
void ConversationStore::supersede_locked(std::vector<const Entry*>& superseded, const Entry& e, bool own_file) {
    std::partition(superseded.begin(), superseded.end(), [&](const Entry* old) { return old->key == e.key; });
    for (const Entry* old : superseded)
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].get() == old) {
                const bool same = old->key == e.key;
                if (!same) ++stats_.dropped;
                drop_locked(i, same && own_file);
                break;
            }
}

bool ConversationStore::put(SavedConversation&& image, uint64_t queue_cap) {
    if (!open_ || !image.stage_images.empty()) return false;
    {
        std::vector<ConversationCheckpoint> kept;
        for (size_t j : stored_checkpoints(refs_of(image.checkpoints))) kept.push_back(std::move(image.checkpoints[j]));
        image.checkpoints = std::move(kept);
    }
    const Checks checks = refs_of(image.checkpoints);
    if (!storable(image.live.ids, image.live.imgs, checks)) return false;
    if (const size_t end = stored_end(image.live.ids, checks); end > 0) {
        image.live.ids.resize(end);
        image.live.imgs = imgs_below(image.live.imgs, (int64_t) end);
        image.live.state_a = {};
        image.live.state_b = {};
        image.live.state_c = {};
        image.live.state_d = {};
        image.live.state_e = {};
    }
    const uint64_t bytes = image.bytes();
    if (!within_budget(bytes) || !within_queue(bytes, queue_cap)) return false;
    std::unique_lock<std::mutex> lk(mu_);
    if (const uint64_t queued = queue_bytes_ + writing_bytes_; !conversation_queue_takes(queued, bytes, queue_cap)) {
        lk.unlock();
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %zu tokens (%llu MiB) is not written "
                          "to disk: %llu MiB still wait for the writer, whose queue holds %llu MiB "
                          "(--conversation-cache-disk-queue-mib)", image.live.ids.size(),
                          (unsigned long long) (bytes >> 20), (unsigned long long) (queued >> 20),
                          (unsigned long long) (queue_cap >> 20));
        return false;
    }
    auto job = std::make_shared<Job>();
    job->image = std::move(image);
    auto fresh = entry_of(image_source(job->image), bytes);
    std::vector<const Entry*> superseded = superseded_locked(*fresh);
    Entry& e = place_locked(std::move(fresh));
    supersede_locked(superseded, e, false);
    job->key = e.key;
    job->name = e.name;
    job->bytes = bytes;
    e.job = job;
    queue_.push_back(job);
    queue_bytes_ += bytes;
    cv_.notify_all();
    return true;
}

uint64_t ConversationStore::write_bytes(size_t tokens) {
    // the write buffer, the files' tables (a hash per MiB, a section per part), the tokens as stored and as indexed
    return kStage + (2ull << 20) + (uint64_t) tokens * 8;
}

bool ConversationStore::may_take(uint64_t bytes) const {
    // a write from the source holds no image in the writer's queue, so the queue's cap does not apply to it
    return bytes <= budget_ && fits(bytes, std::numeric_limits<uint64_t>::max());
}

namespace {
thread_local const ConversationStore* t_writing = nullptr;   // the store whose write() runs on this thread
}

bool ConversationStore::writing_here() const {
    return t_writing == this;
}

bool ConversationStore::write(const ConversationSource& src, std::string& error,
                              const std::function<void()>& progress) try {
    if (!open_ || !src.ids || !src.imgs) { error = "conversation store: nothing to write"; return false; }
    // from its own progress it would wait for write_mu_, which it holds or will take next
    if (writing_here()) { error = "conversation store: a write is in progress on this thread"; return false; }
    struct Here {
        const ConversationStore* was;
        ~Here() { t_writing = was; }
    } here{t_writing};
    t_writing = this;
    // what put() stores of an image: the kept checkpoints, and the live end as of the last one when it is a reply
    // past it
    ConversationSource img = src;
    img.checkpoints.clear();
    for (size_t j : stored_checkpoints(src.checkpoints)) img.checkpoints.push_back(src.checkpoints[j]);
    if (!storable(*src.ids, *src.imgs, img.checkpoints)) {
        error = "conversation store: its checkpoints are not prefixes of it";
        return false;
    }
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    if (const size_t end = stored_end(*src.ids, img.checkpoints); end > 0) {
        ids.assign(src.ids->begin(), src.ids->begin() + (std::ptrdiff_t) end);
        imgs = imgs_below(*src.imgs, (int64_t) end);
        img.ids = &ids;
        img.imgs = &imgs;
        img.live = {};
    }
    Job job;
    job.key = key_of(*img.ids, *img.imgs, img.cvec);
    job.name = conversation_name(identity_, job.key);
    job.bytes = img.bytes();
    if (job.bytes > budget_) {   // the eviction after it would remove it again
        char text[160];
        std::snprintf(text, sizeof text, "conversation store: %.2f GiB of state do not fit the %.2f GiB budget",
                      (double) job.bytes / 1073741824.0, (double) budget_ / 1073741824.0);
        error = text;
        return false;
    }
    if (progress) {
        const auto note = [&progress](ConversationBytes& b) {
            if (!b.read) return;
            b.read = [read = std::move(b.read), &progress](uint64_t o, uint8_t* d, uint64_t n) {
                progress();
                return read(o, d, n);
            };
        };
        for (auto& part : img.live) note(part);
        for (auto& layer : img.kv)
            for (auto& part : layer.parts) note(part);
    }
    {   // after a write in progress on the writer thread, before the queued ones
        std::lock_guard<std::mutex> lk(mu_);
        ++direct_waiting_;
    }
    std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
    while (!wl.try_lock_for(std::chrono::seconds(1)))
        if (progress) progress();
    uint64_t revision = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        --direct_waiting_;
        revision = revision_;
    }
    // The conversation file stays beside its name until it has been checked: the index and the files it names are
    // as they were while this can still fail.  What a write that is not published holds goes whichever way it ends.
    std::string staged;
    struct End {
        ConversationStore& st;
        Job& job;
        const std::string& staged;
        bool published = false;
        ~End() {
            // a failed allocation here leaves the files to a later pass
            try {
                if (!published && !staged.empty()) basalt::platform::remove_file(staged);
            } catch (const std::bad_alloc&) {
            }
            std::lock_guard<std::mutex> lk(st.mu_);
            if (!published) {
                st.release_locked(job.held);
                ++st.stats_.dropped;
            }
            try {
                if (st.queue_.empty()) st.gc_locked(0);
                st.unlink_unread_locked();
            } catch (const std::bad_alloc&) {
            }
            st.cv_.notify_all();
        }
    } end{*this, job, staged};
    uint64_t wrote = 0, whole = 0, file_bytes = 0;
    std::string why;
    Header head{};
    std::vector<Section> table;
    bool ok = write_now(job, img, wrote, whole, why, &staged);
    if (ok) {
        ReadFd rf(staged);
        std::vector<uint64_t> hashes;
        ok = rf.fd >= 0 && basalt::platform::file_size(staged, file_bytes) &&
             read_index(rf.fd, file_bytes, head, table, hashes, why);
        if (!ok && why.empty()) why = "cannot read " + staged;
    }
    // its entry before the file takes its name: from there to the index taking it, nothing allocates
    std::unique_ptr<Entry> fresh;
    if (ok) {
        fresh = entry_of(img, file_bytes);
        fresh->head = head;
        fresh->table = std::move(table);
        fresh->blocks = std::move(job.blocks);
        fresh->check_keys = std::move(job.check_keys);
    }
    std::unique_lock<std::shared_mutex> publication(publish_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    stats_.written_bytes += wrote;
    if (ok && revision != revision_) {
        ok = false;
        why = "the index changed during the write";
    }
    std::vector<const Entry*> superseded;
    if (ok) {
        superseded = superseded_locked(*fresh);
        entries_.reserve(entries_.size() + 1);
        // what the budget keeps once it has evicted every other conversation: this one's files (the queued images
        // are not counted against it)
        std::vector<std::string> held = job.held;
        std::sort(held.begin(), held.end());
        held.erase(std::unique(held.begin(), held.end()), held.end());
        uint64_t kept = file_bytes;
        for (const std::string& name : held)
            if (auto it = parts_.find(name); it != parts_.end()) kept += it->second.bytes;
        if (kept > budget_) {   // its eviction would follow every other one's
            char text[160];
            std::snprintf(text, sizeof text, "its files, %.2f GiB, do not fit the %.2f GiB budget",
                          (double) kept / 1073741824.0, (double) budget_ / 1073741824.0);
            ok = false;
            why = text;
        }
    }
    if (ok && !basalt::platform::rename_replace(staged, dir_ + "/" + job.name)) {
        ok = false;
        why = "cannot replace " + job.name;
    }
    if (ok) {
        fresh->refs = std::move(job.held);
        Entry& e = place_locked(std::move(fresh));
        const uint64_t entry_id = e.id;
        end.published = true;
        ++stats_.written;
        ++stats_.streamed;   // the caller-thread path: no image of it was ever in RAM
        stats_.streamed_bytes += wrote;
        stats_.whole_bytes += whole;
        try {   // indexed: an allocation that fails from here leaves the rest to a later write's eviction
            supersede_locked(superseded, e, true);
            evict_locked();
        } catch (const std::bad_alloc&) {
        }
        ok = std::any_of(entries_.begin(), entries_.end(), [&](const auto& k) { return k->id == entry_id; });
        if (!ok) why = "the budget did not hold it: evicted as it was written";
    }
    if (!ok) error = "conversation store: " + why;
    return ok;
} catch (const std::bad_alloc&) {
    error = "conversation store: allocation failed";
    return false;
}

void ConversationStore::release_locked(const std::vector<std::string>& refs) {
    for (const auto& r : refs) {
        auto it = parts_.find(r);
        if (it != parts_.end() && it->second.refs > 0) --it->second.refs;
    }
}

void ConversationStore::drop_locked(size_t index, bool keep_file) {
    ++revision_;
    Entry& e = *entries_[index];
    if (e.job) {   // queued: it never reaches the disk
        auto it = std::find(queue_.begin(), queue_.end(), e.job);
        if (it != queue_.end()) {
            queue_bytes_ -= (*it)->bytes;
            queue_.erase(it);
        }
        // a write in progress finishes into a file nobody indexes: the writer removes it (see writer)
    } else {
        if (!keep_file) {
            if (reading_.count(e.name)) unlinked_.push_back(e.name);
            else basalt::platform::remove_file(dir_ + "/" + e.name);
        }
        release_locked(e.refs);
    }
    entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
}

void ConversationStore::unlink_unread_locked() {
    for (size_t i = 0; i < unlinked_.size();) {
        const std::string& name = unlinked_[i];
        const auto again =
            std::find_if(entries_.begin(), entries_.end(), [&](const auto& e) { return e->name == name; });
        // open for a read still, or queued again under the name: the next pass
        if (reading_.count(name) || (again != entries_.end() && (*again)->job)) { ++i; continue; }
        if (again == entries_.end()) basalt::platform::remove_file(dir_ + "/" + name);   // else written again: its file
        unlinked_.erase(unlinked_.begin() + (std::ptrdiff_t) i);
    }
}

void ConversationStore::gc_locked(int64_t min_age) {
    const int64_t now = min_age > 0 ? basalt::platform::file_time_now() : 0;
    for (auto it = parts_.begin(); it != parts_.end();) {
        if (it->second.refs > 0 || reading_.count(it->first) || (min_age > 0 && now - it->second.mtime < min_age)) {
            ++it;
            continue;
        }
        const std::string path = dir_ + "/" + it->first;
        uint64_t bytes = 0;
        if (basalt::platform::remove_file(path) || !basalt::platform::file_size(path, bytes)) it = parts_.erase(it);
        else ++it;   // open somewhere (a read in progress): the next pass
    }
}

void ConversationStore::evict_locked() {
    auto total = [&]() { return counted_bytes_locked(); };
    uint64_t have = total();
    if (have > budget_) {   // what nobody uses goes first
        gc_locked(0);
        have = total();
    }
    while (have > budget_) {
        size_t victim = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i]->job && (victim == SIZE_MAX || entries_[i]->used < entries_[victim]->used)) victim = i;
        if (victim == SIZE_MAX) break;
        drop_locked(victim);
        gc_locked(0);
        ++stats_.evicted;
        have = total();
    }
}

void ConversationStore::writer() {
    for (;;) {
        std::shared_ptr<Job> job;
        // one write at a time: a write() holds the files until it has finished, and one that waits goes first
        std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || (!queue_.empty() && direct_waiting_ == 0); });
            if (queue_.empty()) return;   // stop_ with nothing left
            lk.unlock();
            wl.lock();
            lk.lock();
            if (queue_.empty()) {   // dropped meanwhile
                idle_.notify_all();
                continue;
            }
            if (direct_waiting_ > 0 && !stop_) continue;
            job = std::move(queue_.front());
            queue_.pop_front();
            queue_bytes_ -= job->bytes;
            writing_bytes_ = job->bytes;
            busy_ = true;
        }
        std::string why;
        uint64_t wrote = 0, whole = 0;
        const bool ok = write_now(*job, image_source(job->image), wrote, whole, why, nullptr);
        if (!ok) basalt::log::warn("basalt serve", "conversation cache: %s", why.c_str());
        std::unique_lock<std::mutex> lk(mu_);
        writing_bytes_ = 0;
        stats_.written_bytes += wrote;
        Entry* mine = nullptr;
        for (auto& e : entries_) if (e->job == job) mine = e.get();
        if (mine == nullptr) {
            // dropped while it was being written: the file is nobody's
            if (ok) basalt::platform::remove_file(dir_ + "/" + job->name);
            release_locked(job->held);
        } else if (!ok) {
            for (size_t i = 0; i < entries_.size(); ++i)
                if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
            release_locked(job->held);
            ++stats_.dropped;
        } else {
            // the index switches to the file: header and table as written
            std::string why2;
            ReadFd rf(dir_ + "/" + job->name);
            uint64_t file_bytes = 0;
            std::vector<uint64_t> hashes;
            if (rf.fd >= 0 && basalt::platform::file_size(dir_ + "/" + job->name, file_bytes) &&
                read_index(rf.fd, file_bytes, mine->head, mine->table, hashes, why2)) {
                mine->bytes = file_bytes;
                mine->blocks = job->blocks;
                mine->check_keys = job->check_keys;
                mine->refs = std::move(job->held);
                mine->job.reset();
                ++stats_.written;
                over_said_ = false;
                queue_said_ = false;
                stats_.whole_bytes += whole;
            } else {
                for (size_t i = 0; i < entries_.size(); ++i)
                    if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
                rf.close();
                basalt::platform::remove_file(dir_ + "/" + job->name);
                release_locked(job->held);
                ++stats_.dropped;
            }
        }
        if (queue_.empty()) gc_locked(0);   // between bursts: the files the writes left behind
        evict_locked();
        unlink_unread_locked();
        lk.unlock();
        job.reset();   // its image's RAM is free before a flush returns
        lk.lock();
        busy_ = false;
        idle_.notify_all();
    }
}

// Writes `job` from `src`; false with the reason when the volume is short of room or the write failed.
bool ConversationStore::write_now(Job& job, const ConversationSource& src, uint64_t& wrote, uint64_t& whole,
                                  std::string& why, std::string* staged) {
    const uint64_t free_bytes = basalt::platform::disk_free_bytes(dir_);
    if (free_bytes >= kSpaceFloor && job.bytes <= free_bytes - kSpaceFloor)
        return write_job(job, src, wrote, whole, why, staged);
    char text[512];
    std::snprintf(text, sizeof text, "%s has %.1f GiB free, not written (%.1f GiB image, %.0f GiB kept free)",
                  dir_.c_str(), (double) free_bytes / 1073741824.0, (double) job.bytes / 1073741824.0,
                  (double) kSpaceFloor / 1073741824.0);
    why = text;
    return false;
}

// `staged`: the conversation file is left written under a temporary name, given there, for the caller to put in place.
bool ConversationStore::write_job(Job& job, const ConversationSource& img, uint64_t& wrote, uint64_t& whole,
                                  std::string& error, std::string* staged) {
    for (const ConversationKvSource& kv : img.kv)   // the head section keeps held_from + 1, 0 when not known
        if (kv.held_from < -1 || kv.held_from == std::numeric_limits<int64_t>::max()) {
            error = "conversation store: a K/V layer's held cell is out of range";
            return false;
        }
    const std::vector<int32_t>& ids = *img.ids;
    const std::vector<ConversationImageKey>& imgs = *img.imgs;
    const int64_t n_ids = (int64_t) ids.size();
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    // each layer's bytes per cell and per pooled row; whole blocks need every layer's buffers to divide evenly
    std::vector<Rate> rates(img.kv.size());
    bool blocky = !img.kv.empty() && kBlockCells % ib == 0;
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKvSource& kv = img.kv[i];
        for (int k = 0; k < 4; ++k) {
            const uint64_t size = kv.parts[(size_t) k].size;
            rates[i].cell[k] = kv.cells > 0 ? size / (uint64_t) kv.cells : 0;
            if (kv.cells <= 0 || size % (uint64_t) kv.cells) blocky = false;
        }
        const uint64_t pooled = kv.parts[4].size;
        rates[i].row = kv.pooled_rows > 0 ? pooled / (uint64_t) kv.pooled_rows : 0;
        if ((kv.pooled_rows > 0 && pooled % (uint64_t) kv.pooled_rows) || (kv.pooled_rows == 0 && pooled != 0))
            blocky = false;
        if (kv.page_size <= 0 || kBlockCells % kv.page_size || kv.cells < n_ids ||
            (kv.pooled_rows > 0 && kv.pooled_rows < n_ids / ib))
            blocky = false;
    }
    const int64_t nb = blocky ? n_ids / kBlockCells : 0;
    const int64_t tail_from = nb * kBlockCells;
    Aligned stage(kStage);
    if (!stage.p) { error = "no write buffer"; return false; }
    // A part file (block or state): named by its prefix and bytes; written unless it is there already.
    auto part = [&](char kind, Srcs& srcs, Header h, uint64_t& key) -> bool {
        number_blocks(srcs);
        std::vector<uint64_t> hashes;
        if (!hash_srcs(srcs, stage, hashes)) {
            error = "cannot read the state to write";
            return false;
        }
        key = content_key(table_of(srcs), hashes, h.prefix_key);
        const std::string name = part_name(identity_, kind, key);
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = parts_.find(name);
            job.held.push_back(name);
            if (it != parts_.end()) {   // there (or being written by this job): one more reference
                ++it->second.refs;
                whole += it->second.bytes;
                return true;
            }
            PartFile& p = parts_[name];
            p.refs = 1;
            p.mtime = basalt::platform::file_time_now();
        }
        h.identity = identity_;
        h.key = key;
        h.cvec = img.cvec ? 1 : 0;
        std::copy(img.geometry.begin(), img.geometry.end(), h.geometry);
        h.layer_lo = img.layer_lo;
        h.layer_hi = img.layer_hi;
        uint64_t file_bytes = 0;
        const std::string path = dir_ + "/" + name, tmp = temp_path(path);
        auto unnamed = [&] {   // not written: the name goes, or a later write takes the file for there
            std::lock_guard<std::mutex> lk(mu_);
            parts_.erase(name);
            job.held.pop_back();
        };
        bool placed = false;
        try {
            placed = write_container(tmp, h, srcs, &hashes, stage, file_bytes, error) && place(tmp, path, error);
        } catch (const std::bad_alloc&) {
            unnamed();
            throw;
        }
        if (!placed) {
            unnamed();
            return false;
        }
        wrote += file_bytes;
        whole += file_bytes;
        std::lock_guard<std::mutex> lk(mu_);
        parts_[name].bytes = file_bytes;
        return true;
    };
    // the K/V blocks below the tail
    job.blocks.clear();
    for (int64_t b = 0; b < nb; ++b) {
        Srcs srcs;
        const int64_t c0 = b * kBlockCells;
        for (size_t i = 0; i < img.kv.size(); ++i) {
            const ConversationKvSource& kv = img.kv[i];
            for (int k = 0; k < 5; ++k) {
                const uint64_t unit = k < 4 ? rates[i].cell[k] : rates[i].row;
                const uint64_t base = unit * (uint64_t) (k < 4 ? c0 : c0 / ib);
                const uint64_t n = unit * (uint64_t) (k < 4 ? kBlockCells : kBlockCells / ib);
                add(srcs, kK + k, (uint32_t) i, n, kv.parts[(size_t) k], base);
            }
        }
        Header h;
        std::memset(&h, 0, sizeof h);
        h.file_kind = kBlockFile;
        h.prefix_key = key_of(ids.data(), (size_t) (c0 + kBlockCells), imgs, img.cvec);
        h.n_kv = (int64_t) img.kv.size();
        h.block_cells = kBlockCells;
        h.position = b;
        uint64_t key = 0;
        if (!part('b', srcs, h, key)) return false;
        job.blocks.push_back(key);
    }
    // the checkpoints' states
    job.check_keys.clear();
    for (const ConversationCheckpoint* c : img.checkpoints) {
        Srcs srcs;
        add_state(srcs, state_bytes(*c), 0);
        Header h;
        std::memset(&h, 0, sizeof h);
        h.file_kind = kStateFile;
        h.prefix_key = key_of(ids.data(), c->ids.size(), imgs, img.cvec);
        h.n_ids = 0;
        h.position = (int64_t) c->ids.size();
        uint64_t key = 0;
        if (!part('s', srcs, h, key)) return false;
        job.check_keys.push_back(key);
    }
    // the conversation file: tokens, pictures, the live state, the checkpoints, the K/V shapes and its tail
    Srcs srcs;
    srcs.reserve(16 + img.checkpoints.size() + img.kv.size() * 7);
    add(srcs, kIds, 0, ids.size() * 4, host_bytes(ids.data(), ids.size() * 4));
    add(srcs, kImgs, 0, imgs.size() * sizeof(ConversationImageKey),
        host_bytes(imgs.data(), imgs.size() * sizeof(ConversationImageKey)));
    bool live_checked = false;   // a checkpoint at the live end: its state file holds the live state
    for (const ConversationCheckpoint* c : img.checkpoints)
        live_checked = live_checked || (int64_t) c->ids.size() == n_ids;
    if (!live_checked) add_state(srcs, img.live, kLive);
    for (size_t j = 0; j < img.checkpoints.size(); ++j) {
        Section& s = add(srcs, kCheck, (uint32_t) j, 0);
        s.meta[0] = (int64_t) img.checkpoints[j]->ids.size();
        s.meta[1] = (int64_t) img.checkpoints[j]->imgs.size();
        s.meta[2] = (int64_t) job.check_keys[j];
        s.meta[3] = (int64_t) img.checkpoints[j]->source;
    }
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKvSource& kv = img.kv[i];
        Section& s = add(srcs, kKvHead, (uint32_t) i, 0);
        const int64_t meta[8] = {kv.format, kv.cells, kv.heads, kv.head_dim, kv.page_size, kv.pooled_rows, kv.idx_dim,
                                 kv.held_from + 1};
        std::copy(meta, meta + 8, s.meta);
        Section& r = add(srcs, kKvRate, (uint32_t) i, 0);
        for (int k = 0; k < 4; ++k) r.meta[k] = (int64_t) rates[i].cell[k];
        r.meta[4] = (int64_t) rates[i].row;
        r.meta[5] = kv.cells;
        for (int k = 0; k < 5; ++k) {
            const ConversationBytes& buf = kv.parts[(size_t) k];
            // with no blocks the rates are not needed: the whole buffer is the tail
            const uint64_t base = nb == 0 ? 0 : (k < 4 ? rates[i].cell[k] * (uint64_t) tail_from
                                                       : rates[i].row * (uint64_t) (tail_from / ib));
            const uint64_t n = buf.size > base ? buf.size - base : 0;
            add(srcs, kK + k, (uint32_t) i, n, buf, base);
        }
    }
    add(srcs, kRefs, 0, job.blocks.size() * 8, host_bytes(job.blocks.data(), job.blocks.size() * 8));
    Header h;
    std::memset(&h, 0, sizeof h);
    h.file_kind = kConversationFile;
    h.identity = identity_;
    h.key = job.key;
    std::copy(img.geometry.begin(), img.geometry.end(), h.geometry);
    h.layer_lo = img.layer_lo;
    h.layer_hi = img.layer_hi;
    h.cvec = img.cvec ? 1 : 0;
    h.n_ids = n_ids;
    h.n_imgs = (int64_t) imgs.size();
    h.n_checks = (int64_t) img.checkpoints.size();
    h.n_kv = (int64_t) img.kv.size();
    h.block_cells = nb > 0 ? kBlockCells : 0;
    h.n_blocks = nb;
    uint64_t conv_bytes = 0;
    const std::string path = dir_ + "/" + job.name, tmp = temp_path(path);
    if (!write_container(tmp, h, srcs, nullptr, stage, conv_bytes, error)) return false;
    if (staged) *staged = tmp;
    else if (!place(tmp, path, error)) return false;
    wrote += conv_bytes;
    whole += conv_bytes;
    return true;
}

void ConversationStore::flush(const std::function<void()>& waiting) {
    std::unique_lock<std::mutex> lk(mu_);
    while (!idle_.wait_for(lk, std::chrono::seconds(1), [&] { return queue_.empty() && !busy_; })) {
        if (!waiting) continue;
        lk.unlock();
        waiting();
        lk.lock();
    }
}

ConversationStore::Stats ConversationStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.files = 0;
    s.bytes = 0;
    for (const auto& e : entries_)
        if (e->mine) { ++s.files; s.bytes += e->bytes; }
    for (const auto& [n, p] : parts_) s.bytes += p.bytes;
    s.counted = counted_bytes_locked();
    s.budget = budget_;
    s.refused_budget = refused_budget_.load();
    s.refused_volume = refused_volume_.load();
    s.refused_queue = refused_queue_.load();
    return s;
}

uint64_t ConversationStore::counted_bytes_locked() const {
    uint64_t t = 0;
    for (const auto& e : entries_)
        if (!e->job) t += e->bytes;
    // (a file nothing refers to that a read still holds open goes when the read closes it, not by an eviction)
    for (const auto& [n, p] : parts_) if (p.refs > 0 || !reading_.count(n)) t += p.bytes;
    return t;
}

uint64_t ConversationStore::queued_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_bytes_ + writing_bytes_;
}

bool ConversationStore::takes(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_) return false;
    if (!conversation_queue_takes(queued_bytes(), bytes, queue_cap)) {
        ++refused_queue_;
        return false;
    }
    return true;
}

bool ConversationStore::within_budget(uint64_t bytes) const {
    if (bytes <= budget_) return true;
    ++refused_budget_;
    if (!over_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to disk: the "
                          "budget is %llu MiB (--conversation-cache-disk-mib)", (unsigned long long) (bytes >> 20),
                          (unsigned long long) (budget_ >> 20));
    return false;
}

bool ConversationStore::within_queue(uint64_t bytes, uint64_t queue_cap) const {
    if (bytes <= queue_cap) return true;
    if (!queue_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to disk: larger "
                          "than the %llu MiB of RAM a write may hold (--conversation-cache-disk-queue-mib)",
                          (unsigned long long) (bytes >> 20), (unsigned long long) (queue_cap >> 20));
    return false;
}

bool ConversationStore::fits(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_ || !within_budget(bytes) || !within_queue(bytes, queue_cap)) return false;
    const uint64_t queued = queued_bytes(), free_bytes = basalt::platform::disk_free_bytes(dir_);
    const bool room = free_bytes >= kSpaceFloor && queued <= free_bytes - kSpaceFloor &&
                      bytes <= free_bytes - kSpaceFloor - queued;
    if (!room) ++refused_volume_;
    if (!room && !full_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: %s has %.1f GiB free, so conversations are not written "
                          "to disk until it has room (%.0f GiB kept free)", dir_.c_str(), (double) free_bytes / 1073741824.0,
                          (double) kSpaceFloor / 1073741824.0);
    else if (room && full_said_.exchange(false))
        basalt::log::info("basalt serve", "conversation cache: %s has room again", dir_.c_str());
    return room;
}

ConversationSource conversation_image_source(const SavedConversation& image) { return image_source(image); }

ConversationsToStore conversation_cache_to_store(ConversationCache& cache, ConversationStore& store, int64_t shortest,
                                                 const std::function<bool(const SavedConversation&)>& stored,
                                                 const std::function<bool()>& admitted,
                                                 const std::function<void()>& waiting) {
    ConversationsToStore r;
    r.admitted = admitted();
    while (!r.admitted) {
        // one write at most: what the store holds already leaves without one, the rest waits for a later step
        auto image = cache.take_oldest([&](const SavedConversation& c) {
            return (int64_t) c.live.ids.size() >= shortest && c.bytes() <= store.budget() && c.stage_images.empty() &&
                   (r.written == 0 || stored(c));
        });
        if (!image) break;
        if (!stored(*image)) {
            // written here, from the image: one the store does not hold once the write returns goes back to the cache
            std::string error;
            if (!store.write(image_source(*image), error, waiting)) {
                const size_t tokens = image->live.ids.size();
                bool back = true;
                if (image->from_slot) cache.put_slot(std::move(*image), SIZE_MAX);
                else back = cache.put(std::move(*image));
                basalt::log::warn("basalt serve", "conversation cache: %zu tokens not moved to disk (%s); %s", tokens,
                                  error.c_str(), back ? "they stay in RAM" : "dropped");
                break;
            }
            ++r.written;
        }
        ++r.left;
        r.bytes += image->bytes();
        image.reset();
        r.admitted = admitted();
    }
    return r;
}

uint64_t conversation_store_hash_file(const std::string& path, uint64_t seed) {
    uint64_t h = seed, size = 0;
    basalt::platform::file_size(path, size);
    h = conversation_store_hash(&size, sizeof size, h);
    const int fd = basalt::platform::open_fd_utf8(path);
    std::vector<uint8_t> buf((size_t) 64 << 10);
    const uint64_t n = std::min<uint64_t>(buf.size(), size);
    for (int i = 0; i < 16 && fd >= 0 && n > 0; ++i) {
        const uint64_t off = (size - n) / 15 * (uint64_t) i;
        if (!basalt::platform::pread_all(fd, buf.data(), n, off)) break;
        h = conversation_store_hash(buf.data(), (size_t) n, h);
    }
    basalt::platform::close_fd(fd);
    return h;
}

}  // namespace basalt::core
