// include/basalt/core/conversation_store.hpp - parked conversations on disk, the tier under the RAM cache.
//
// A conversation leaves the session (a switch to another one, an eviction from the RAM cache, the end of the process)
// as a SavedConversation; the store writes it to its directory and keeps an index of every conversation it may
// restore: the live tokens, the pictures in them and the checkpoint lengths.  A later prompt that starts with one of
// those prefixes reads it back cut at that prefix (the K/V up to it, the running state there, the root checkpoint)
// instead of reading the tokens again - after a restart too, since the index is rebuilt from the files.
//
// A conversation is one file for its tokens, live state and the K/V past its last whole block, plus shared files: one
// per block of K/V cells and one per checkpoint state, each named by its token prefix and its bytes.  The same
// conversation written again a few turns on writes only its new blocks and states; files no conversation refers to
// are removed.  Every name carries the identity it was written under (the model file and every setting
// that changes the state's bytes).  Reads are fail-closed: header, section table and every 1 MiB block of payload carry
// hashes, a shared file must match its name, and any mismatch drops the conversation.  The directory keeps to a byte
// budget, least recently used conversations first.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

/// The stored-conversation format, written in every file header; a file of another format is dropped.  Change it
/// whenever the stored bytes of a conversation change: the file layouts, the snapshot layout, the K/V or GDN state
/// layout, a checkpoint state.
inline constexpr uint32_t kConversationFormat = 2;

/// K/V cells per block file: the granularity a streamed park's blocks and its tail are cut at.  The store writes and
/// the model's streamed seam reads agree on it, so a tail begins at a block boundary and each block's cells fill its
/// slot exactly.  serve hands it to the model's save_cells_streaming() so both cut at the same granularity.
inline constexpr int64_t kConversationBlockCells = 4096;

struct ConversationStoreBuffer;

/// Whether the writer's queue takes an image of `bytes` behind `queued` bytes of images (waiting or being written):
/// while they stay within `cap` together.  The cap is the RAM the images on their way to the disk hold at one time
/// (--conversation-cache-disk-queue-mib), so an image larger than it is never taken.
inline bool conversation_queue_takes(uint64_t queued, uint64_t bytes, uint64_t cap) {
    return bytes <= cap && queued <= cap - bytes;
}

/// One K/V layer's bytes per cell (k, v and their scales) and per pooled row, as the model knows them.  A streamed
/// write is given these instead of the cells themselves: the full K/V never lives in host memory.
struct ConversationRate {
    uint64_t cell[4] = {0, 0, 0, 0};
    uint64_t row = 0;
};

/// Fills `dst` (slot_bytes) with one K/V block's payload for a streamed write: every layer's k, v, k_scale, v_scale
/// cells over the block's range and its pooled rows, in section order (layer 0's k, v and scales, pooled, then the
/// next layer's, ...).  False with `error` on failure; the store reads the slot after this returns.
using StreamBlockSource = std::function<bool(int64_t block, uint8_t* dst, uint64_t slot_bytes, std::string& error)>;

/// Bytes one K/V block file's payload holds: every layer's k, v, k_scale and v_scale cells over the block's range
/// and its pooled rows.  A streamed block is drawn through a slot of exactly this size; serve uses this figure to
/// size the windowed gate's host-RAM footprint for a streamed park.
uint64_t conversation_block_payload_bytes(const std::vector<ConversationRate>& rates,
                                          const std::vector<ConversationKv>& kv, int64_t ib);

/// The K/V bytes of the cells [0, cells) of every layer: what a streamed park writes in block files for that range
/// (`conversation_block_payload_bytes` is one block of it).  A streamed park's image holds only the tails, so this,
/// not the image's size, is the figure the folder grows by.
uint64_t conversation_kv_range_bytes(const std::vector<ConversationRate>& rates, int64_t ib, int64_t cells);

class ConversationStore {
public:
    /// Cells behind one pooled row of a K/V layer's index (before open).
    void set_row_cells(int64_t cells) { row_cells_ = cells > 0 ? cells : 1; }
    /// Cells behind one pooled row of the indexer (what set_row_cells was given): the divisor a block's pooled rows are cut by.
    int64_t row_cells() const { return row_cells_; }
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        uint64_t entry_id = 0;
        int64_t stored = 0;   ///< the conversation's whole length; tokens == stored is the aligned continuation a streamed restore reads
    };
    struct Stats {
        size_t files = 0, written = 0, restored = 0, evicted = 0, dropped = 0;
        uint64_t bytes = 0, written_bytes = 0, read_bytes = 0;
        uint64_t whole_bytes = 0;   ///< what the written conversations hold, their shared files counted in full
    };

    ConversationStore();
    ~ConversationStore();
    ConversationStore(const ConversationStore&) = delete;
    ConversationStore& operator=(const ConversationStore&) = delete;

    /// Creates `dir` if needed and indexes the files written under `identity`.  `budget` bytes of files at most (every
    /// identity's files count).  False with `error` when the directory cannot be used.
    bool open(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error);
    bool enabled() const { return open_; }

    /// The longest stored prefix of `prompt` (live tokens or a checkpoint, with the same pictures and control-vector
    /// state), at most prompt.size() - 1 tokens; tokens == 0 when there is none.
    Match best(const int32_t* prompt, size_t n, const std::vector<ConversationImageKey>& images, bool cvec) const;

    /// Bytes `load` allocates for `m` (the RAM admission's figure).
    uint64_t load_bytes(const Match& m) const;

    /// The image of `m` cut at m.tokens: `out.live` is the state there, `out.kv` the K/V up to it, `out.checkpoints`
    /// the chain's root (its shortest checkpoint) and that state once more when it is a checkpoint.  A file that fails
    /// any check is deleted and false returned with `error`; the file stays otherwise (a later prompt may match it).
    bool load(const Match& m, SavedConversation& out, std::string& error);

    /// Streaming restore's block read: reads block `block` of `m`'s conversation into `buf` (buf_bytes =
    /// conversation_block_payload_bytes), the file's sections copied back-to-back in the order the writer cut them -
    /// the very layout the model's block seam reads.  With the conversation's tail and rates read alongside, a
    /// parked conversation's K/V comes back block by block without the whole image ever landing in host RAM.
    bool read_block(const Match& m, int64_t block, uint8_t* buf, uint64_t buf_bytes, std::string& error);

    /// The streaming restore's read: the small parts, the rates and the K/V tail of `m`'s conversation, cut at
    /// m.tokens exactly as `load` cuts them, but with the blocks left out - the serve loop draws each one through
    /// `read_block` into a window-pool slot beside this call, so the whole image never lands in host RAM.  `out.kv`
    /// carries each layer's tail alone: the metadata describes the whole extent (as the park's save_tail wrote it),
    /// the buffers hold the cells [tail_from, extent) and nothing else - the sizes conversation_kv_restore_tail
    /// validates.  `rates` comes back for the caller to size the block slot.  A conversation still queued, not yet
    /// on disk, is refused.
    bool load_streaming(const Match& m, SavedConversation& out, std::vector<ConversationRate>& rates,
                        std::string& error);

    /// Queues `image` for writing; the writer thread owns it from here.  Files it supersedes (the same conversation
    /// a turn back) are dropped.  False, with nothing queued and a line that says why, when the image is larger than
    /// the budget or than `queue_cap`, or the queue does not take it now (conversation_queue_takes).
    bool put(SavedConversation&& image, uint64_t queue_cap);
    /// Whether the queue takes an image of `bytes` now (conversation_queue_takes): one that fits() may still wait for
    /// the images ahead of it.  A caller asks before it copies a conversation off the card.
    bool takes(uint64_t bytes, uint64_t queue_cap) const;

    /// Writes `image` to disk without holding its whole K/V in host memory: the tokens, pictures, checkpoints and
    /// their states and each layer's K/V tail are in `image`, the block cells are drawn one slot at a time through
    /// `blocks`, and `rates` gives each layer's bytes per cell and per pooled row.  Produces the same files as `put`
    /// for the same conversation.  `write_bytes` is what the write puts in the folder (conversation_kv_range_bytes
    /// over the block cells plus the image's own parts): the queue is capped by the RAM the job holds, the volume's
    /// free-space floor by `write_bytes`, which is the larger.  False when the queue is over its byte cap or the
    /// image is not valid.
    bool put_streaming(SavedConversation&& image, std::vector<ConversationRate> rates, StreamBlockSource blocks,
                       uint64_t queue_cap, uint64_t write_bytes);

    /// Whether an image with these live tokens is stored or queued.
    bool holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const;

    /// Waits until every queued image is written.
    void flush();

    Stats stats() const;
    uint64_t queued_bytes() const;
    /// Whether an image of `bytes` would be written: it is within the budget and within `queue_cap`, and the volume
    /// keeps its floor free after the queue and the image.  A caller asks before it copies a conversation off the
    /// card, so none is copied for the writer to drop.  Each refusal is said once, until it ends.
    bool fits(uint64_t bytes, uint64_t queue_cap) const;

private:
    struct Entry;
    struct Job;
    struct PartFile {                        ///< a block or state file: its size and the conversations that use it
        uint64_t bytes = 0;
        int refs = 0;
        int64_t mtime = 0;
    };
    void writer();
    bool write_job(Job& job, uint64_t& wrote, uint64_t& whole, std::string& error);
    void admit_locked(std::shared_ptr<Job> job, uint64_t bytes);   ///< drops what it supersedes, adds the entry, queues it
    Entry* find_entry_locked(const Match& m) const;
    void evict_locked();
    void drop_locked(size_t index);
    void release_locked(const std::vector<std::string>& refs);
    void gc_locked(int64_t min_age);         ///< removes unused block and state files at least `min_age` s old
    /// Whether the budget holds an image of `bytes` at all.  One larger would push every other conversation out and
    /// then itself: it is not written, which is said once until a conversation is written again.
    bool within_budget(uint64_t bytes) const;
    /// Whether `queue_cap` holds an image of `bytes` at all.  One larger is not written, which is said once until a
    /// conversation is written again.
    bool within_queue(uint64_t bytes, uint64_t queue_cap) const;

    std::string dir_;
    mutable std::atomic<bool> full_said_{false};   ///< fits() said the volume is full, once until it has room again
    mutable std::atomic<bool> over_said_{false};   ///< within_budget() said an image is larger than the budget
    mutable std::atomic<bool> queue_said_{false};  ///< within_queue() said an image is larger than the queue's cap
    uint64_t identity_ = 0, budget_ = 0;
    bool open_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::vector<std::unique_ptr<Entry>> entries_;
    std::map<std::string, PartFile> parts_;   ///< block and state files of this identity, by name
    std::deque<std::shared_ptr<Job>> queue_;
    uint64_t queue_bytes_ = 0, writing_bytes_ = 0, clock_ = 0, next_id_ = 0;
    bool stop_ = false, busy_ = false;
    Stats stats_;
    std::vector<std::unique_ptr<ConversationStoreBuffer>> read_bufs_;   ///< the loads' aligned read buffers, kept
    std::thread thread_;
    int64_t row_cells_ = 1;
};

/// The 64-bit hash the store's identity and file checks use (XXH64's rounds).
uint64_t conversation_store_hash(const void* data, size_t n, uint64_t seed);
/// `seed` hashed on with a file's size and samples of its bytes: what names the model file in a store's identity.
uint64_t conversation_store_hash_file(const std::string& path, uint64_t seed);

}  // namespace basalt::core
