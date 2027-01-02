// src/core/conversation_store_format.hpp - the conversation store container format and its readers and writers, shared by the store translation units.
#pragma once

#include "basalt/core/conversation_store.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

namespace conversation_store_format {

constexpr char kMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'C', 'V'};
constexpr uint64_t kAlign = 4096;
constexpr uint64_t kBlock = 1ull << 20;    // one hash per block
constexpr uint64_t kStage = 8ull << 20;    // one write
constexpr uint64_t kPiece = 4ull << 20;    // one read
constexpr int kReaders = 8;                // reads in flight
constexpr uint64_t kSpaceFloor = 4ull << 30;   // a write leaves this much of the volume free
constexpr int64_t kBlockCells = ConversationStore::kBlockCells;   // K/V cells per block file
constexpr int64_t kOrphanAge = 60;         // seconds: a younger unreferenced file may be another process's write
constexpr int64_t kRefreshEvery = 1;       // seconds between looks at what other processes stored (best())
// The locks the processes on one directory share, in a folder of their own beside the conversations (a listing of the
// directory's files never meets them).
const char* const kShared = ".shared";
const char* const kLockName = ".shared/lock";      // held by what removes or places files in the directory
const char* const kWriterName = ".shared/writer";  // held by the process that writes a conversation
// The serving threads take these locks with a bound: a holder that does not let go costs a dropped write or an
// unlocked pass (the fallbacks below already are), never the request loop that waited for it.
constexpr int64_t kDirLockWaitMs = 10000;     // the directory lock: a pass over the listing waits this long
constexpr int64_t kWriterLockWaitMs = 30000;  // the writer lock: one conversation write at a time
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
    uint32_t file_kind, one;                   // `one`: 1 in every file
    uint64_t identity, key, prefix_key, file_bytes;
    int64_t geometry[18];
    int64_t layer_lo, layer_hi;
    int64_t n_ids, n_imgs, n_checks, n_kv;
    int64_t block_cells, n_blocks, position;   // a block's index, a state's tokens, a conversation's adapter id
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

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

inline uint64_t blocks_of(uint64_t bytes) { return bytes == 0 ? 0 : (bytes - 1) / kBlock + 1; }

inline bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline std::string hex16(uint64_t v) {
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

inline std::string conversation_name(uint64_t identity, uint64_t key) { return hex16(identity) + "-" + hex16(key) + kExt; }

inline std::string part_name(uint64_t identity, char kind, uint64_t key) {
    return hex16(identity) + "-" + kind + hex16(key) + kExt;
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

// Streaming XXH64 hasher matching conversation_store_hash() at every byte boundary.
// digest() is non-destructive, so repeated update() + digest() hashes growing prefixes in linear time.
class Xxh64Stream {
public:
    explicit Xxh64Stream(uint64_t seed) noexcept { reset(seed); }

    void reset(uint64_t seed) noexcept;
    void update(const void* data, size_t n) noexcept;
    uint64_t digest() const noexcept;

private:
    uint64_t total_len_ = 0;
    uint64_t seed_ = 0;
    uint64_t v1_ = 0;
    uint64_t v2_ = 0;
    uint64_t v3_ = 0;
    uint64_t v4_ = 0;
    uint8_t buf_[32]{};
    uint32_t buf_len_ = 0;
};

uint64_t key_from_ids_hash(uint64_t ids_hash, size_t n, const std::vector<ConversationImageKey>& imgs);

// What the hash of a key's tokens starts from: 1 for the base model, else the adapter's id hashed.
uint64_t adapter_seed(uint64_t adapter);
uint64_t key_of(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, uint64_t adapter);

uint64_t key_of(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, uint64_t adapter);

// Computes prefix keys for a conversation's token stream and images in a single Xxh64Stream pass.
// Records the root checkpoint and block boundaries while advancing so load's call order (live, root, blocks)
// never re-hashes tokens from 0, and advances an image cursor monotonically when `imgs` is sorted by `start`.
// Any query behind the stream cursor that was not cached falls back to key_of().
class PrefixKeyCursor {
public:
    PrefixKeyCursor(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, uint64_t adapter,
                    int64_t root_tokens = -1, int64_t block_step = 0, int64_t n_blocks = 0)
        : ids_(ids), imgs_(imgs), adapter_(adapter), stream_(adapter_seed(adapter)),
          imgs_sorted_(std::is_sorted(imgs.begin(), imgs.end(),
                                      [](const ConversationImageKey& a, const ConversationImageKey& b) {
                                          return a.start < b.start;
                                      })),
          root_tokens_(root_tokens) {
        if (block_step > 0 && n_blocks > 0) {
            const int64_t max_blocks = static_cast<int64_t>(ids.size() / static_cast<size_t>(block_step));
            n_blocks_ = std::min(n_blocks, max_blocks);
            if (n_blocks_ > 0) block_step_ = block_step;
        }
    }

    uint64_t at(int64_t prefix_tokens) {
        if (root_ready_ && prefix_tokens == root_tokens_) return root_key_;
        if (block_step_ > 0 && prefix_tokens > 0 && prefix_tokens % block_step_ == 0) {
            const int64_t b = prefix_tokens / block_step_ - 1;
            if (b >= 0 && static_cast<size_t>(b) < block_keys_.size()) return block_keys_[static_cast<size_t>(b)];
        }
        if (static_cast<size_t>(prefix_tokens) < hashed_)
            return key_of(ids_.data(), static_cast<size_t>(prefix_tokens), imgs_, adapter_);
        for (;;) {
            int64_t stop = prefix_tokens;
            if (!root_ready_ && root_tokens_ >= 0 && static_cast<size_t>(root_tokens_) >= hashed_ && root_tokens_ < stop)
                stop = root_tokens_;
            if (next_block_ < n_blocks_) {
                const int64_t bt = (next_block_ + 1) * block_step_;
                if (bt >= static_cast<int64_t>(hashed_) && bt < stop) stop = bt;
            }
            const size_t n = static_cast<size_t>(stop);
            if (n > hashed_) {
                stream_.update(ids_.data() + hashed_, (n - hashed_) * sizeof(int32_t));
                hashed_ = n;
            }
            const uint64_t k = key_at(stream_.digest(), stop);
            if (!root_ready_ && stop == root_tokens_) {
                root_key_ = k;
                root_ready_ = true;
            }
            if (next_block_ < n_blocks_ && stop == (next_block_ + 1) * block_step_) {
                block_keys_.push_back(k);
                ++next_block_;
            }
            if (stop == prefix_tokens) return k;
        }
    }

private:
    uint64_t key_at(uint64_t ids_hash, int64_t tokens) {
        if (!imgs_sorted_) return key_from_ids_hash(ids_hash, static_cast<size_t>(tokens), imgs_);
        while (img_end_ < imgs_.size() && imgs_[img_end_].start < tokens) ++img_end_;
        uint64_t h = ids_hash;
        for (size_t i = 0; i < img_end_; ++i) {
            h = conversation_store_hash(&imgs_[i].start, sizeof imgs_[i].start, h);
            h = conversation_store_hash(&imgs_[i].hash, sizeof imgs_[i].hash, h);
        }
        return h;
    }

    const std::vector<int32_t>& ids_;
    const std::vector<ConversationImageKey>& imgs_;
    uint64_t adapter_ = 0;
    Xxh64Stream stream_;
    bool imgs_sorted_ = true;
    size_t hashed_ = 0;
    size_t img_end_ = 0;
    int64_t root_tokens_ = -1;
    uint64_t root_key_ = 0;
    bool root_ready_ = false;
    int64_t block_step_ = 0;
    int64_t n_blocks_ = 0;
    int64_t next_block_ = 0;
    std::vector<uint64_t> block_keys_;
};

// the images of `all` that start before `tokens`
std::vector<ConversationImageKey> imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens);

size_t count_imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens);

// a part file's key: its token prefix and its bytes (the sections' shapes and their block hashes)
uint64_t content_key(const std::vector<Section>& table, const std::vector<uint64_t>& hashes, uint64_t prefix_key);

Section& add(Srcs& v, uint32_t kind, uint32_t index, uint64_t n, ConversationBytes from = {}, uint64_t base = 0);

// bytes in host memory, read in place
ConversationBytes host_bytes(const void* data, uint64_t n);

std::array<ConversationBytes, 5> state_bytes(const ConversationCheckpoint& c);

uint64_t state_size(const ConversationCheckpoint& c);

// an image in RAM as a write reads it
ConversationSource image_source(const SavedConversation& img);

void add_state(Srcs& v, const std::array<ConversationBytes, 5>& state, uint32_t index);

// the table of `srcs` with each section's first block hash; the number of block hashes
uint64_t number_blocks(Srcs& srcs);

std::vector<Section> table_of(const Srcs& srcs);

// the block hashes of `srcs` (numbered): read in place where the source is contiguous, else copied to `stage`; false
// when a copy failed
bool hash_srcs(const Srcs& srcs, Aligned& stage, std::vector<uint64_t>& hashes);

// the temporary file a write of `path` goes through, in the same directory
std::string temp_path(const std::string& path);

// `tmp`, written whole, becomes `path`
bool place(const std::string& tmp, const std::string& path, std::string& error);

// Exact byte length write_container() writes for `srcs` (deterministic from section sizes alone).
inline uint64_t container_bytes(const Srcs& srcs) {
    const uint64_t table_bytes = (uint64_t) srcs.size() * sizeof(Section);
    const uint64_t hash_offset = align_up(kAlign + table_bytes, kAlign);
    uint64_t hash_count = 0;
    for (const auto& s : srcs) hash_count += blocks_of(s.s.bytes);
    uint64_t at = align_up(hash_offset + hash_count * 8, kAlign);
    for (const auto& s : srcs) at = align_up(at + s.s.bytes, kAlign);
    return at;
}

// Writes `srcs` (numbered) under `h` (kind, identity, keys and counts set) to the temporary file `tmp`, which the
// caller puts in place.  `hashes`: the block hashes when known, else computed on the way.  The file's size in
// `file_bytes`.
bool write_container(const std::string& tmp, Header h, Srcs& srcs, std::vector<uint64_t>* known, Aligned& stage,
                     uint64_t& file_bytes, std::string& error);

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

// header, table and hashes of an open file; false when any check fails
bool read_index(int fd, uint64_t file_bytes, Header& h, std::vector<Section>& table, std::vector<uint64_t>& hashes,
                std::string& error);

// Reads the parts with a few threads (each its own aligned buffer of kPiece bytes from `bufs`, allocated on first
// use and kept; one that could not be allocated is tried again on the next read), up to the first failure; a fault
// names the file it was in.  `landed` grows by each piece as it lands.
Read read_parts(const std::vector<Source>& files, const std::vector<Part>& parts, uint64_t& bytes_read,
                std::string& error, size_t& bad_file, std::vector<std::unique_ptr<Aligned>>& bufs,
                std::atomic<uint64_t>* landed = nullptr);

// the K/V shapes a conversation file records: a layer's bytes per cell (k, v and their scales) and per pooled row
struct Rate {
    uint64_t cell[4] = {0, 0, 0, 0};
    uint64_t row = 0;
};

// Name parts: `<16 hex>-<16 hex>.bcs` a conversation, `<16 hex>-b<16 hex>.bcs` a block, `-s` a state.
enum class NameKind { kOther, kConversation, kBlock, kState };
NameKind name_kind(const std::string& name, const std::string& prefix);

// What a cut at `tokens` reads: the state there (a checkpoint's ordinal, else -1: the stored live state), the
// K/V up to it and the chain's root (the shortest checkpoint, the end of the system prompt in practice: a new chat or
// an edited history goes on from it).  The checkpoints between stay on disk for the prompts that match them.
struct Cut {
    int live = -1;
    int root = -1;
};

inline Cut plan_cut(const std::vector<int64_t>& checks, int64_t tokens) {
    Cut c;
    for (size_t j = 0; j < checks.size(); ++j)
        if (checks[j] == tokens) c.live = (int) j;
    int64_t shortest = tokens;
    for (size_t j = 0; j < checks.size(); ++j)
        if (checks[j] < shortest) { shortest = checks[j]; c.root = (int) j; }
    return c;
}

// bytes of a K/V buffer for `cells` cells (data and scales scale with the cells; pooled rows with the stored row width)
inline uint64_t kv_part_bytes(uint32_t kind, uint64_t stored, int64_t stored_cells, int64_t stored_rows, int64_t cells,
                       int64_t rows) {
    if (kind == kPooled) return stored_rows > 0 && rows > 0 ? stored / (uint64_t) stored_rows * (uint64_t) rows : 0;
    if (stored_cells <= 0) return 0;
    return stored / (uint64_t) stored_cells * (uint64_t) cells;
}

}  // namespace conversation_store_format

using namespace conversation_store_format;

// The directory's lock file for this process, taken once however deep the calls that hold it go.  The OS lock is
// taken before the caller takes mu_, so a holder that does not let go costs a dropped operation, never a
// mutex held through the wait; dir_lock_mu_ keeps a nested scope from mistaking an acquisition still in
// progress for a held lock.  Fail-closed: when the outermost acquisition fails, held() is false and the
// caller skips the operation that needed the lock - a depth counted without holding it would let two
// processes remove and place files in one directory at once.
class ConversationStore::DirLock {
public:
    explicit DirLock(ConversationStore& st) : st_(st) {
        std::lock_guard<std::mutex> guard(st_.dir_lock_mu_);
        if (st_.dir_lock_depth_++ > 0) return;   // nested: the outermost scope holds (or failed) the OS lock
        try {
            if (!basalt::platform::lock_file_within(st_.dir_ + "/" + kLockName, kDirLockWaitMs, st_.dir_lock_,
                                                    [] { basalt::core::progress_beat(); })) {
                basalt::log::warn("basalt serve", "conversation cache: cannot lock %s/%s: %s (%lld ms waited)",
                                  st_.dir_.c_str(), kLockName,
                                  basalt::platform::os_error_text((uint32_t) basalt::platform::lock_errno()).c_str(),
                                  (long long) basalt::platform::lock_waited_ms());
                return;   // depth stays counted, held stays false: nested scopes report the failure too
            }
        } catch (...) {
            --st_.dir_lock_depth_;   // no DirLock object is made: do not leave the depth counted
            throw;
        }
        st_.dir_lock_held_ = true;
    }
    ~DirLock() {
        std::lock_guard<std::mutex> guard(st_.dir_lock_mu_);
        if (--st_.dir_lock_depth_ == 0) {
            basalt::platform::unlock_file(st_.dir_lock_);
            st_.dir_lock_held_ = false;
        }
    }
    DirLock(const DirLock&) = delete;
    DirLock& operator=(const DirLock&) = delete;
    /// Whether the directory's OS lock is held (nested scopes report the outermost acquisition).
    bool held() const { return st_.dir_lock_held_; }

private:
    ConversationStore& st_;
};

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
    uint64_t hits = 0;                        ///< restores (including RAM-tier hits before spilling to disk)
    int64_t mtime = 0;                        ///< last written or read, by any process (the file's write time)
    bool mine = true;                         ///< written under this identity (others count for the budget only)
    uint64_t adapter = 0;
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

}  // namespace basalt::core
