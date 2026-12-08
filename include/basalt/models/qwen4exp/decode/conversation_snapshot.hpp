#pragma once

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <string>
#include <thread>

namespace basalt::core {

// Caller synchronizes the device before saving, and after restoring all layers.
// include_index is false for the draft layer (its attention has no indexer).
size_t conversation_kv_bytes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index,
                             size_t* full_segments = nullptr);
// A nonzero unchanged_tokens is valid only for storage retained from an image
// actually restored into this session, bounded by every subsequent rewrite.
// Equal token IDs alone do not establish that its K/V bytes are unchanged.
bool conversation_kv_save(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error,
                          int64_t unchanged_tokens = 0, size_t* reused_bytes = nullptr,
                          ConversationSegmentPool* pool = nullptr);
// The tail of a streamed park: captures only the cells [tail_from, upto) - the K/V past the last whole block - into
// the image's buffers; the blocks themselves stream device-to-slot-to-disk.  The metadata describes the whole extent.
bool conversation_kv_save_tail(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                               int64_t tail_from, int64_t upto, bool include_index, std::string& error);
// The same tail taken from an image already in hand rather than out of a device state: the buffers' cells
// [tail_from, extent) and the whole extent's metadata, byte for byte what save_tail of that state writes.  A layer
// whose cells the seam cannot read from a pool - a batch-spec draft's, kept in the drafter's store - is captured
// whole by its owner and cut here.
bool conversation_kv_tail_from_image(ConversationKv& tail, const ConversationKv& whole, int64_t tail_from,
                                     std::string& error);
// The restore side's mirror: writes the cells [tail_from, upto) - the small remainder that rode in the conversation
// file - back into the device from the image's buffers; the caller streams the blocks themselves slot-to-device.
// Write-only, like the block seam: the resident refill a restored conversation needs is the caller's, once every
// write - tail and blocks - has landed.
bool conversation_kv_restore_tail(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                  int64_t tail_from, int64_t upto, bool include_index, std::string& error);
// One K/V layer's bytes per cell and per pooled row - the rates a streamed park's block seam and the store's
// put_streaming are given.  Pure geometry: the layout's byte counts over its cells and rows.
bool conversation_kv_rates(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index,
                           ConversationRate& rates, std::string& error);
// The resident refill a streamed restore needs once every write - its tail and every block - has landed: the
// authoritative pools back the resident copies before any attention reads.  The streaming seams are write-only, so
// the caller runs this after the last block.  `upto` is the restored conversation's length.
bool conversation_kv_settle(const QsaState& state, const ModelGeometry& g, int64_t upto, std::string& error);

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, size_t& bytes, std::string& error);
// No CUDA calls or destination writes. Used for whole-session prevalidation.
bool conversation_kv_validate(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                              int64_t upto, bool include_index, std::string& error);
bool conversation_kv_restore(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                             int64_t upto, bool include_index, std::string& error);

// One K/V layer of a parked conversation for a streamed block: its device state and whether its attention carries an
// indexer - the QSA layers do, the draft layer's does not, so its image holds no pooled rows.  A layer whose cells do
// not sit in a pool the seam can read - a batch-spec draft's, which lives in the drafter's own K/V store - carries
// `image` (the whole layer, buffers in this file's order) and no state: its block is a copy, not a transfer.
struct ConversationKvLayer {
    const QsaState* state = nullptr;
    bool index = false;
    const ConversationKv* image = nullptr;
};

// The D2H half of a streamed park: fills `slot` with the cells [cell_start, cell_start + cell_count) of every layer -
// K, V, their scales and the pooled rows, per layer in the order the block file's section table records - drawn with
// the same `rates` and `row_cells` the conversation is put with, so the slot lays out exactly as the file reads it.
// `upto` is the conversation's whole cell count.  The caller has synchronized the device; the store reads the slot
// after this returns.
bool conversation_kv_block_save(uint8_t* slot, const ConversationKvLayer* layers, size_t n_layers,
                                const ModelGeometry& g, const std::vector<ConversationRate>& rates,
                                int64_t row_cells, int64_t cell_start, int64_t cell_count, int64_t upto,
                                std::string& error);
// The H2D half: writes those cells back from `slot`, the mirror of conversation_kv_block_save.  Residency is settled
// by the caller once after the last block, not per block.
bool conversation_kv_block_restore(uint8_t* slot, const ConversationKvLayer* layers, size_t n_layers,
                                   const ModelGeometry& g, const std::vector<ConversationRate>& rates,
                                   int64_t row_cells, int64_t cell_start, int64_t cell_count, int64_t upto,
                                   std::string& error);
// The K/V up to `upto` of `from` into `to` (the same layout) without a host copy: what a save of `from` and a
// restore of it into `to` leave there.
bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto,
                          bool include_index, std::string& error);
// Diagnostic read-back after a synchronized restore. Uses 64 KiB of stack
// workspace, compares authoritative bytes and resident draft-ring pages, and
// fingerprints the authoritative payload only. Never changes model state.
bool conversation_kv_verify(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, uint64_t& fingerprint, std::string& error);

struct ConversationStateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};
/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& sizes, std::string& error);
/// The same for one session's layer carve: `gdn` covers its `gdn_alloc` rows; the per-QSA-layer sizes
/// apply to each owned state [qsa_ord0, qsa_ord0 + qsa_alloc).  Rejects an inconsistent carve.  Checkpoints,
/// snapshots and their validation all use this: a session saves and restores only the state it owns.
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& session, ConversationStateSizes& sizes,
                                std::string& error);
bool conversation_checkpoint_validate(const ConversationCheckpoint& checkpoint, const SessionState& session,
                                      const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_save(ConversationCheckpoint& checkpoint, const SessionState& session,
                                  const ModelGeometry& g, std::string& error);
/// Overwrites the running state of layers [layer_lo, layer_hi) in a whole-model checkpoint with `part`'s, a session
/// that holds those layers (another card's share of a prompt read).  The caller has synchronized `part`'s device.
bool conversation_checkpoint_save_layers(ConversationCheckpoint& checkpoint, const SessionState& part,
                                         const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi, std::string& error);
/// The bytes of one checkpoint of this session's carve: what its host parts add up to, and the size of the device buffer
/// a deferred save snapshots into.
size_t conversation_checkpoint_bytes(const SessionState& session, const ModelGeometry& g);
/// A server's running state carries a head before these parts: the PLE hash's last tokens and the pictures it names.
inline constexpr int kRunningMaxImages = 4096;
inline constexpr size_t kRunningHeadBytes = 3 * sizeof(int32_t) + (size_t) kRunningMaxImages * 4 * sizeof(int32_t);
/// The same save with the host copy off the caller's critical path (basalt/core/checkpoint_transfer.hpp): the checkpoint's
/// bytes are valid only once the deferral has finished.  Without a deferral buffer it is a plain save.
bool conversation_checkpoint_save_deferred(CheckpointDeferral& deferral, ConversationCheckpoint& checkpoint,
                                           const SessionState& session, const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_restore(const ConversationCheckpoint& checkpoint, SessionState& session,
                                     const ModelGeometry& g, std::string& error);

struct ConversationView {
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
    bool cvec;
};
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session,
                                 const ModelGeometry& g, const QsaState& draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g,
                                         const QsaState& draft, size_t& bytes, std::string& error);
// The capture estimate includes retained capacity and transient segment directories;
// only estimate - reuse.bytes() requires additional physical RAM. Capture consumes
// the uniquely owned reusable buffers, including on failure.
// Caller admits the estimate before invoking capture. Allocation failures propagate
// to the RAM policy; the active session is never modified by capture.
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& session, const ModelGeometry& g,
                                const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState& draft, std::string& error);
enum class ConversationRestore { restored, invalid, transfer_failed };
// Invalid images are rejected before any CUDA call/write. Transfer failure may
// leave partial state: caller MUST NOT continue inference from that session.
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState& draft,
                                                   std::string& error);

// The same with `draft == nullptr`: an image WITHOUT the draft layer's K/V (kv holds the session's own QSA layers
// only).  A layer split's later stages park this way; the draft ring is saved once, with the first stage's image.
// An image is validated and restored with the same kind of call it was saved with (a K/V layer count mismatch is
// rejected as invalid).
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session, const ModelGeometry& g,
                                 const QsaState* draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                         size_t& bytes, std::string& error);
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& session,
                                const ModelGeometry& g, const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error);
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error);

} // namespace basalt::core
