// src/core/conversation_store_write.cpp - writing a conversation into the store: entries, put, the writer thread and the container writes.
#include "basalt/core/conversation_store.hpp"
#include "conversation_store_format.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <optional>


namespace basalt::core {

// ------------------------------------------------------------------------------------------------ writing

namespace {

using Checks = std::vector<const ConversationCheckpoint*>;

// The same live prefix can be saved with different checkpoint boundaries or kinds.
std::string snapshot_name(uint64_t identity, uint64_t key, const Checks& checks) {
    for (const auto* c : checks) {
        const uint64_t boundary[] = {c->ids.size(), (uint64_t) c->source};
        key = conversation_store_hash(boundary, sizeof boundary, key);
    }
    return conversation_name(identity, key);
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
        if (c->ids.empty() || c->ids.size() > ids.size() || !std::equal(c->ids.begin(), c->ids.end(), ids.begin()) ||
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

// What a write-ahead block's exact K/V shape is: geometry, layer carve and adapter, and every layer's format and
// buffer extents.  A proof from write_block is reused only when the turn-end image has the same shape (so the file's
// sections still name these dimensions), the same token/image prefix, and the caller's generation still matches.
uint64_t block_shape_of(const ConversationSource& img) {
    std::vector<uint64_t> v;
    v.reserve(18 + 3 + 3 + img.kv.size() * 13);
    for (int64_t x : img.geometry) v.push_back((uint64_t) x);
    v.push_back((uint64_t) img.layer_lo);
    v.push_back((uint64_t) img.layer_hi);
    v.push_back(img.adapter);
    v.push_back((uint64_t) img.kv.size());
    for (const ConversationKvSource& kv : img.kv) {
        v.push_back((uint64_t) kv.format);
        v.push_back((uint64_t) kv.heads);
        v.push_back((uint64_t) kv.head_dim);
        v.push_back((uint64_t) kv.page_size);
        v.push_back((uint64_t) kv.idx_dim);
        v.push_back((uint64_t) kv.held_from);
        v.push_back(kv.pooled_rows > 0 ? 1u : 0u);
        // per-cell / per-row rates, not the total extent: a block written at 8192 tokens and the turn-end image at
        // 10001 tokens have different backing sizes and cell counts, but the same slice dimensions per block
        for (int k = 0; k < 4; ++k)
            v.push_back(kv.cells > 0 ? kv.parts[(size_t) k].size / (uint64_t) kv.cells : 0);
        v.push_back(kv.pooled_rows > 0 ? kv.parts[4].size / (uint64_t) kv.pooled_rows : 0);
    }
    return conversation_store_hash(v.data(), v.size() * sizeof(uint64_t), 0x9e3779b97f4a7c15ull);
}

}  // namespace

/// A block snapshot queued on the caller's thread: every K/V slice of one 4096-token block copied into host memory
/// with the shapes and readers the store's block writer needs.  The readers point into `data`, which never moves once
/// the job is queued; the device-side source can be appended to, restored or freed while the worker hashes and writes.
struct ConversationStore::BlockJob {
    struct PartData {
        std::vector<uint8_t> bytes;
        uint64_t base = 0;
    };
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    uint64_t adapter = 0;
    int64_t block = 0, block_end = 0;
    uint64_t lease = 0, proof_gen = 0;
    uint64_t prefix_key = 0, shape = 0;
    std::vector<ConversationKvSource> kv;
    std::vector<std::array<PartData, 5>> data;
    Srcs srcs;
    Header header{};
    std::string error;
    bool ok = false;
};

// Validates one complete block exactly as write_block does and copies its K/V bytes out of `img` into `job` (on the
// caller's thread).  The caller catches allocation failures and reports them in `error`.
bool ConversationStore::prepare_block_job(const ConversationSource& img, int64_t block, BlockJob& job, std::string& error) {
    if (!img.ids || !img.imgs) { error = "conversation store: nothing to write"; return false; }
    if (img.kv.empty() || block < 0) { error = "conversation store: no such block"; return false; }
    const int64_t n_ids = (int64_t) img.ids->size();
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    const int64_t need_cells = (block + 1) * kBlockCells;
    std::vector<Rate> rates(img.kv.size());
    bool blocky = kBlockCells % ib == 0;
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
        if (kv.page_size <= 0 || kBlockCells % kv.page_size || kv.cells < need_cells ||
            (kv.pooled_rows > 0 && kv.pooled_rows < need_cells / ib))
            blocky = false;
    }
    const int64_t c0 = block * kBlockCells;
    if (!blocky || need_cells > n_ids) { error = "conversation store: the block is not complete"; return false; }
    // Only the token prefix up to this block is needed by the worker: a later append does not change the block's name.
    job.ids.assign(img.ids->begin(), img.ids->begin() + (std::ptrdiff_t) (c0 + kBlockCells));
    job.imgs = *img.imgs;
    job.geometry = img.geometry;
    job.layer_lo = img.layer_lo;
    job.layer_hi = img.layer_hi;
    job.adapter = img.adapter;
    job.block = block;
    job.block_end = c0 + kBlockCells;
    job.shape = block_shape_of(img);
    Xxh64Stream prefix_stream(adapter_seed(img.adapter));
    prefix_stream.update(job.ids.data(), job.ids.size() * sizeof(int32_t));
    job.prefix_key = key_from_ids_hash(prefix_stream.digest(), job.ids.size(), job.imgs);

    job.kv.resize(img.kv.size());
    job.data.resize(img.kv.size());
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKvSource& in = img.kv[i];
        ConversationKvSource& out = job.kv[i];
        out.format = in.format;
        out.cells = in.cells;
        out.heads = in.heads;
        out.head_dim = in.head_dim;
        out.page_size = in.page_size;
        out.pooled_rows = in.pooled_rows;
        out.idx_dim = in.idx_dim;
        out.held_from = in.held_from;
        out.shared = in.shared;
        for (int k = 0; k < 5; ++k) {
            const uint64_t rate = k < 4 ? rates[i].cell[k] : rates[i].row;
            const uint64_t base = rate * (uint64_t) (k < 4 ? c0 : c0 / ib);
            const uint64_t n = rate * (uint64_t) (k < 4 ? kBlockCells : kBlockCells / ib);
            BlockJob::PartData& pd = job.data[i][(size_t) k];
            pd.base = base;
            pd.bytes.resize((size_t) n);
            if (n > 0 && (!in.parts[(size_t) k].read || !in.parts[(size_t) k].read(base, pd.bytes.data(), n))) {
                error = "conversation store: cannot read the block to write";
                return false;
            }
            out.parts[(size_t) k].size = in.parts[(size_t) k].size;
            BlockJob::PartData* part = &pd;
            out.parts[(size_t) k].view = [part](uint64_t o, uint64_t c) -> const uint8_t* {
                if (o < part->base || c > part->bytes.size() || o - part->base > part->bytes.size() - c) return nullptr;
                return part->bytes.data() + (o - part->base);
            };
            out.parts[(size_t) k].read = [part](uint64_t o, uint8_t* d, uint64_t c) -> bool {
                if (o < part->base || o - part->base > part->bytes.size() || c > part->bytes.size() - (o - part->base))
                    return false;
                if (c) std::memcpy(d, part->bytes.data() + (o - part->base), (size_t) c);
                return true;
            };
            add(job.srcs, kK + (uint32_t) k, (uint32_t) i, n, out.parts[(size_t) k], base);
        }
    }
    std::memset(&job.header, 0, sizeof job.header);
    job.header.file_kind = kBlockFile;
    job.header.prefix_key = job.prefix_key;
    job.header.n_kv = (int64_t) img.kv.size();
    job.header.block_cells = kBlockCells;
    job.header.position = block;
    return true;
}

// The entry of a conversation of `bytes`, not indexed yet: what its indexing allocates, allocated.
std::unique_ptr<ConversationStore::Entry> ConversationStore::entry_of(const ConversationSource& c, uint64_t bytes) const {
    auto e = std::make_unique<Entry>();
    e->key = key_of(*c.ids, *c.imgs, c.adapter);
    e->name = snapshot_name(identity_, e->key, c.checkpoints);
    e->bytes = bytes;
    e->adapter = c.adapter;
    e->ids = *c.ids;
    e->imgs = *c.imgs;
    for (const ConversationCheckpoint* k : c.checkpoints) {
        e->checks.push_back((int64_t) k->ids.size());
        e->sources.push_back((uint8_t) k->source);
    }
    return e;
}

// Indexes `e`.  With room for one more entry reserved, nothing here allocates.
ConversationStore::Entry& ConversationStore::place_locked(std::unique_ptr<Entry> e) {
    ++revision_;
    e->used = ++clock_;
    e->mtime = basalt::platform::file_time_now();
    e->id = ++next_id_;
    entries_.push_back(std::move(e));
    return *entries_.back();
}

// A rewrite replaces only the same snapshot. Other checkpoint sets still serve older branches.
void ConversationStore::drop_previous_locked(const Entry& fresh, bool keep_file) {
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& old = *entries_[i];
        if (&old != &fresh && old.mine && old.name == fresh.name) {
            drop_locked(i, keep_file);
            return;
        }
    }
}

bool ConversationStore::put(SavedConversation&& image, uint64_t queue_cap) {
    if (!open_ || !image.stage_images.empty()) return false;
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
    DirLock dl(*this);   // before mu_: the eviction below runs under the directory's lock, without waiting on it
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
    // Refuse without draining the LRU when even the reclaimable files cannot fund the incoming image.
    // Otherwise trim the LRU before queuing; a write or read in progress cannot be evicted.
    if (const uint64_t counted = counted_bytes_locked(); counted > budget_ - bytes) {
        if (projected_budget_locked(bytes, counted)) evict_locked(bytes);
        const uint64_t have = counted_bytes_locked();
        if (have > budget_ - bytes) {
            ++refused_budget_;
            const bool say = !over_said_.exchange(true);
            lk.unlock();
            if (say)
                basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to "
                                  "disk: the folder holds %llu MiB of %llu MiB and no eviction can make room "
                                  "(--conversation-cache-disk-mib)", (unsigned long long) (bytes >> 20),
                                  (unsigned long long) (have >> 20), (unsigned long long) (budget_ >> 20));
            return false;
        }
    }
    auto job = std::make_shared<Job>();
    job->image = std::move(image);
    auto fresh = entry_of(image_source(job->image), bytes);
    Entry& e = place_locked(std::move(fresh));
    // The previous snapshot is dropped only after the replacement has been written and indexed (writer()):
    // dropping it here, at queue time, loses both copies when the write then fails - a writer-lock timeout
    // included.  The old entry and its file stay until the replacement lands.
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

void ConversationStore::hold_ahead_locked(const std::string& name, uint64_t lease) {
    ++behind_held_[name][lease];
}

// A published snapshot takes one reference of every part it names; drop the matching write-ahead hold, if any.
void ConversationStore::consume_held_locked(const std::vector<std::string>& names) {
    for (const std::string& name : names) {
        auto bit = behind_held_.find(name);
        if (bit == behind_held_.end() || bit->second.empty()) continue;
        if (auto pit = parts_.find(name); pit != parts_.end() && pit->second.refs > 0) --pit->second.refs;
        auto lit = bit->second.begin();
        if (--lit->second <= 0) bit->second.erase(lit);
        if (bit->second.empty()) behind_held_.erase(bit);
    }
}

void ConversationStore::release_ahead_locked(uint64_t lease) {
    for (auto it = behind_held_.begin(); it != behind_held_.end();) {
        auto lit = it->second.find(lease);
        if (lit != it->second.end()) {
            if (auto pit = parts_.find(it->first); pit != parts_.end())
                pit->second.refs = std::max(0, pit->second.refs - lit->second);
            it->second.erase(lit);
        }
        if (it->second.empty()) it = behind_held_.erase(it);
        else ++it;
    }
    ahead_proofs_.erase(lease);
}

void ConversationStore::record_ahead_proof_locked(const std::string& name, uint64_t key, uint64_t prefix_key,
                                                  uint64_t shape, int64_t block, uint64_t lease, uint64_t proof_gen) {
    if (lease == 0 || proof_gen == 0) return;
    AheadProof& ap = ahead_proofs_[lease];
    if (ap.gen == 0) ap.gen = proof_gen;
    else if (ap.gen != proof_gen) {   // the cells changed incarnation: earlier blocks can no longer be proven
        ap.blocks.clear();
        ap.gen = proof_gen;
    }
    auto it = ap.blocks.find(block);
    if (it != ap.blocks.end() && (it->second.name != name || it->second.prefix_key != prefix_key ||
                                  it->second.shape != shape))
        ap.blocks.erase(it);   // conflicting proof for one generation: do not reuse either file
    else if (it == ap.blocks.end())
        ap.blocks.emplace(block, AheadBlockProof{block, key, name, prefix_key, shape});
}

namespace {
thread_local const ConversationStore* t_writing = nullptr;   // the store whose write() runs on this thread
}

bool ConversationStore::writing_here() const {
    return t_writing == this;
}

bool ConversationStore::write(const ConversationSource& src, std::string& error,
                              const std::function<void()>& progress,
                              uint64_t proof_lease, uint64_t proof_gen) try {
    if (!open_ || !src.ids || !src.imgs) { error = "conversation store: nothing to write"; return false; }
    // from its own progress it would wait for write_mu_, which it holds or will take next
    if (writing_here()) { error = "conversation store: a write is in progress on this thread"; return false; }
    // queued write-ahead blocks of this lease must have published their files and proofs before the snapshot reads
    // them; a failed block simply leaves no proof and the snapshot hashes that block itself
    if (proof_lease != 0) wait_blocks(proof_lease);
    struct Here {
        const ConversationStore* was;
        ~Here() { t_writing = was; }
    } here{t_writing};
    t_writing = this;
    // what put() stores of an image: its checkpoints, and the live end as of the last one when it is a reply
    // past it
    ConversationSource img = src;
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
    job.proof_lease = proof_lease;
    job.proof_gen = proof_gen;
    job.key = key_of(*img.ids, *img.imgs, img.adapter);
    job.name = snapshot_name(identity_, job.key, img.checkpoints);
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
        if (!projected_budget_locked(job.bytes, counted_bytes_locked())) {
            ++refused_budget_;
            cv_.notify_all();
            error = "conversation store: the disk budget has no room for the write";
            return false;
        }
        revision = revision_;
        active_write_ = &job;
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
            DirLock dl(st);   // before mu_: the clean-up below runs under the directory's lock
            std::lock_guard<std::mutex> lk(st.mu_);
            st.active_write_ = nullptr;
            if (!published) {
                st.release_locked(job.held);
                ++st.stats_.dropped;
            }
            try {
                if (st.queue_.empty()) st.gc_locked(0);
                st.unlink_unread_locked();
            } catch (const std::bad_alloc&) {
            }
            basalt::platform::unlock_file(st.writer_lock_);
            st.cv_.notify_all();
        }
    } end{*this, job, staged};
    uint64_t wrote = 0, whole = 0, file_bytes = 0;
    std::string why;
    Header head{};
    std::vector<Section> table;
    bool ok = write_now(job, img, wrote, whole, why, &staged, false, progress);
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
    std::optional<DirLock> dl;   // before publish_mu_ / mu_: the rename below needs the directory's lock
    if (ok) dl.emplace(*this);
    std::unique_lock<std::shared_mutex> publication(publish_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    stats_.written_bytes += wrote;
    if (ok && revision != revision_) {
        ok = false;
        why = "the index changed during the write";
    }
    if (ok) {
        entries_.reserve(entries_.size() + 1);
        // what the budget keeps once it has evicted every other conversation: this one's files against the whole
        // budget — the queued images count against it too, and files larger than it are not put in place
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
    if (ok && !dl->held()) {
        ok = false;
        why = "cannot lock the directory";
    } else if (ok && !basalt::platform::rename_replace(staged, dir_ + "/" + job.name)) {
        ok = false;
        why = "cannot replace " + job.name;
    }
    if (ok) {
        // the snapshot's references now own the parts; the write-ahead holds they replace can go
        consume_held_locked(job.held);
        if (job.proof_lease != 0) ahead_proofs_.erase(job.proof_lease);
        fresh->refs = std::move(job.held);
        Entry& e = place_locked(std::move(fresh));
        const uint64_t entry_id = e.id;
        end.published = true;
        active_write_ = nullptr;
        ++stats_.written;
        ++stats_.streamed;   // the caller-thread path: no image of it was ever in RAM
        stats_.streamed_bytes += wrote;
        stats_.whole_bytes += whole;
        try {   // indexed: an allocation that fails from here leaves the rest to a later write's eviction
            drop_previous_locked(e, true);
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

bool ConversationStore::write_block(const ConversationSource& img, int64_t block, std::string& error, uint64_t lease,
                                    uint64_t proof_gen) try {
    if (!open_ || !img.ids || !img.imgs) { error = "conversation store: nothing to write"; return false; }
    if (img.kv.empty() || block < 0) { error = "conversation store: no such block"; return false; }
    const std::vector<int32_t>& ids = *img.ids;
    const std::vector<ConversationImageKey>& imgs = *img.imgs;
    const int64_t n_ids = (int64_t) ids.size();
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    const int64_t need_cells = (block + 1) * kBlockCells;
    std::vector<Rate> rates(img.kv.size());
    bool blocky = kBlockCells % ib == 0;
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
        if (kv.page_size <= 0 || kBlockCells % kv.page_size || kv.cells < need_cells ||
            (kv.pooled_rows > 0 && kv.pooled_rows < need_cells / ib))
            blocky = false;
    }
    const int64_t c0 = block * kBlockCells;
    if (!blocky || need_cells > n_ids) { error = "conversation store: the block is not complete"; return false; }
    Xxh64Stream prefix_stream(adapter_seed(img.adapter));
    prefix_stream.update(ids.data(), (size_t) (c0 + kBlockCells) * sizeof(int32_t));
    const uint64_t prefix_key = key_from_ids_hash(prefix_stream.digest(), (size_t) (c0 + kBlockCells), imgs);
    const uint64_t shape = proof_gen != 0 ? block_shape_of(img) : 0;
    Srcs srcs;
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKvSource& kv = img.kv[i];
        for (int k = 0; k < 5; ++k) {
            const uint64_t rate = k < 4 ? rates[i].cell[k] : rates[i].row;
            const uint64_t base = rate * (uint64_t) (k < 4 ? c0 : c0 / ib);
            const uint64_t n = rate * (uint64_t) (k < 4 ? kBlockCells : kBlockCells / ib);
            add(srcs, kK + (uint32_t) k, (uint32_t) i, n, kv.parts[(size_t) k], base);
        }
    }
    Header h;
    std::memset(&h, 0, sizeof h);
    h.file_kind = kBlockFile;
    h.prefix_key = prefix_key;
    h.n_kv = (int64_t) img.kv.size();
    h.block_cells = kBlockCells;
    h.position = block;
    std::unique_lock<std::timed_mutex> wl(write_mu_, std::try_to_lock);
    if (!wl.owns_lock()) { error = "conversation store: writer busy"; return false; }
    Aligned stage(kStage);
    if (!stage.p) { error = "conversation store: no write buffer"; return false; }
    // A speculative block can always fall back to the turn-end write.
    struct WriterGuard {
        basalt::platform::FileLock lock;
        ~WriterGuard() { basalt::platform::unlock_file(lock); }
    } writer;
    if (!basalt::platform::try_lock_file(dir_ + "/" + kWriterName, writer.lock)) {
        error = "conversation store: cannot lock the store for writing";
        return false;
    }
    {
        DirLock dl(*this);
        if (!dl.held()) { error = "conversation store: cannot lock the directory"; return false; }
        std::lock_guard<std::mutex> lk(mu_);
        refresh_locked();
    }
    number_blocks(srcs);
    std::vector<uint64_t> hashes;
    if (!hash_srcs(srcs, stage, hashes)) {
        error = "conversation store: cannot read the block to write";
        return false;
    }
    const uint64_t key = content_key(table_of(srcs), hashes, prefix_key);
    const std::string name = part_name(identity_, 'b', key);
    uint64_t file_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto pit = parts_.find(name);
        if (pit != parts_.end()) {
            ++pit->second.refs;
            hold_ahead_locked(name, lease);
            record_ahead_proof_locked(name, key, prefix_key, shape, block, lease, proof_gen);
            return true;
        }
    }
    h.identity = identity_;
    h.key = key;
    std::copy(img.geometry.begin(), img.geometry.end(), h.geometry);
    h.layer_lo = img.layer_lo;
    h.layer_hi = img.layer_hi;
    const std::string path = dir_ + "/" + name, tmp = temp_path(path);
    if (!write_container(tmp, h, srcs, &hashes, stage, file_bytes, error)) return false;
    // Check the store and volume limits before publishing the block: a speculative block must not push the store
    // over its budget or the volume below its floor, and a refusal must leave nothing behind.
    bool room = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t counted = counted_bytes_locked();
        if (file_bytes > budget_ || counted > budget_ - file_bytes) {
            room = false;
            error = "conversation store: the disk budget has no room for the block";
        } else if (basalt::platform::disk_free_bytes(dir_) < kSpaceFloor) {
            room = false;
            error = "conversation store: the volume has no room for the block";
        }
    }
    if (!room) {
        basalt::platform::remove_file(tmp);
        return false;
    }
    if (!place(tmp, path, error)) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        PartFile& pf = parts_[name];
        pf.bytes = file_bytes;
        ++pf.refs;
        pf.mtime = basalt::platform::file_time_now();
        hold_ahead_locked(name, lease);
        record_ahead_proof_locked(name, key, prefix_key, shape, block, lease, proof_gen);
    }
    return true;
} catch (const std::bad_alloc&) {
    error = "conversation store: allocation failed";
    return false;
}

namespace {
constexpr size_t kBlockQueueDepth = 2;   // host block snapshots queued/running at once (one 1M block is ~50 MiB)
}

bool ConversationStore::publish_prepared_block(BlockJob& job, uint64_t lease, uint64_t proof_gen, bool background,
                                               std::string& error) try {
    if (!open_) { error = "conversation store: not open"; return false; }
    std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
    if (background)
        wl.lock();
    else if (!wl.try_lock()) {
        error = "conversation store: writer busy";
        return false;
    }
    Aligned stage(kStage);
    if (!stage.p) { error = "conversation store: no write buffer"; return false; }
    struct WriterGuard {
        basalt::platform::FileLock lock;
        ~WriterGuard() { basalt::platform::unlock_file(lock); }
    } writer;
    if (background) {
        if (!basalt::platform::lock_file_within(dir_ + "/" + kWriterName, kWriterLockWaitMs, writer.lock, {})) {
            error = "conversation store: cannot lock the store for writing";
            return false;
        }
    } else if (!basalt::platform::try_lock_file(dir_ + "/" + kWriterName, writer.lock)) {
        error = "conversation store: cannot lock the store for writing";
        return false;
    }
    {
        DirLock dl(*this);
        if (!dl.held()) { error = "conversation store: cannot lock the directory"; return false; }
        std::lock_guard<std::mutex> lk(mu_);
        refresh_locked();
    }
    number_blocks(job.srcs);
    std::vector<uint64_t> hashes;
    if (!hash_srcs(job.srcs, stage, hashes)) {
        error = "conversation store: cannot read the block to write";
        return false;
    }
    const uint64_t key = content_key(table_of(job.srcs), hashes, job.prefix_key);
    const std::string name = part_name(identity_, 'b', key);
    uint64_t file_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto pit = parts_.find(name);
        if (pit != parts_.end()) {
            ++pit->second.refs;
            hold_ahead_locked(name, lease);
            record_ahead_proof_locked(name, key, job.prefix_key, job.shape, job.block, lease, proof_gen);
            return true;
        }
    }
    Header h = job.header;
    h.identity = identity_;
    h.key = key;
    std::copy(job.geometry.begin(), job.geometry.end(), h.geometry);
    h.layer_lo = job.layer_lo;
    h.layer_hi = job.layer_hi;
    const std::string path = dir_ + "/" + name, tmp = temp_path(path);
    if (!write_container(tmp, h, job.srcs, &hashes, stage, file_bytes, error)) return false;
    bool room = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t counted = counted_bytes_locked();
        if (file_bytes > budget_ || counted > budget_ - file_bytes) {
            room = false;
            error = "conversation store: the disk budget has no room for the block";
        } else if (basalt::platform::disk_free_bytes(dir_) < kSpaceFloor) {
            room = false;
            error = "conversation store: the volume has no room for the block";
        }
    }
    if (!room) {
        basalt::platform::remove_file(tmp);
        return false;
    }
    if (!place(tmp, path, error)) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        PartFile& pf = parts_[name];
        pf.bytes = file_bytes;
        ++pf.refs;
        pf.mtime = basalt::platform::file_time_now();
        hold_ahead_locked(name, lease);
        record_ahead_proof_locked(name, key, job.prefix_key, job.shape, job.block, lease, proof_gen);
    }
    return true;
} catch (const std::bad_alloc&) {
    error = "conversation store: allocation failed";
    return false;
}

bool ConversationStore::queue_block(const ConversationSource& src, int64_t block, std::string& error, uint64_t lease,
                                    uint64_t proof_gen) try {
    if (!open_) { error = "conversation store: not open"; return false; }
    auto job = std::make_shared<BlockJob>();
    if (!prepare_block_job(src, block, *job, error)) return false;
    job->lease = lease;
    job->proof_gen = proof_gen;
    {
        std::unique_lock<std::mutex> lk(mu_);
        block_cv_.wait(lk, [&] {
            return stop_ || block_queue_.size() + (active_block_ != nullptr ? 1u : 0u) < kBlockQueueDepth;
        });
        if (stop_) { error = "conversation store: stopping"; return false; }
        block_queue_.push_back(std::move(job));
    }
    block_cv_.notify_all();
    return true;
} catch (const std::bad_alloc&) {
    error = "conversation store: allocation failed";
    return false;
}

bool ConversationStore::block_lease_pending_locked(uint64_t lease) const {
    if (active_block_ != nullptr && active_block_->lease == lease) return true;
    for (const auto& j : block_queue_)
        if (j->lease == lease) return true;
    return false;
}

void ConversationStore::wait_blocks(uint64_t lease) {
    if (lease == 0) return;
    std::unique_lock<std::mutex> lk(mu_);
    block_cv_.wait(lk, [&] { return !block_lease_pending_locked(lease); });
}

void ConversationStore::block_writer() {
    platform::low_priority_thread_io();
    for (;;) {
        std::shared_ptr<BlockJob> job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            block_cv_.wait(lk, [&] { return stop_ || !block_queue_.empty(); });
            if (block_queue_.empty()) {
                if (stop_) return;
                continue;
            }
            job = std::move(block_queue_.front());
            block_queue_.pop_front();
            active_block_ = job.get();
            block_cv_.notify_all();
        }
        std::string err;
        bool ok = false;
        try {
            ok = publish_prepared_block(*job, job->lease, job->proof_gen, /*background=*/true, err);
        } catch (const std::bad_alloc&) {
            err = "conversation store: allocation failed";
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job->ok = ok;
            job->error = err;
            active_block_ = nullptr;
            block_cv_.notify_all();
        }
        if (!ok) basalt::log::info("basalt serve", "write-behind: queued K/V block %lld not persisted ahead (%s); the turn-end park writes it",
                                  (long long) job->block, err.c_str());
        job.reset();
    }
}

void ConversationStore::release_ahead(uint64_t lease) {
    if (!open_) return;
    wait_blocks(lease);   // queued blocks may still publish holds under this lease
    DirLock dl(*this);
    std::lock_guard<std::mutex> lk(mu_);
    release_ahead_locked(lease);
    if (!dl.held()) return;   // the local hold is gone, but only a locked cleanup may remove files
    try {
        if (queue_.empty()) gc_locked(0);
        unlink_unread_locked();
    } catch (const std::bad_alloc&) {
    }
}

void ConversationStore::writer() {
    // Favor foreground reads while allowing saves to progress on a busy drive.
    platform::low_priority_thread_io();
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
            active_write_ = job.get();
            busy_ = true;
        }
        std::string why;
        const char* oom = nullptr;
        uint64_t wrote = 0, whole = 0;
        bool ok = false;
        try {
            ok = write_now(*job, image_source(job->image), wrote, whole, why, nullptr, true, {});
        } catch (const std::bad_alloc&) {
            ok = false;
            oom = "conversation store: allocation failed";
        }
        if (!ok) basalt::log::warn("basalt serve", "conversation cache: %s", oom ? oom : why.c_str());
        std::unique_lock<std::mutex> lk(mu_);
        writing_bytes_ = 0;
        active_write_ = nullptr;
        stats_.written_bytes += wrote;
        Entry* mine = nullptr;
        for (auto& e : entries_) if (e->job == job) mine = e.get();
        if (mine == nullptr) {
            // dropped while it was being written: the file is nobody's
            if (ok) {
                try { basalt::platform::remove_file(dir_ + "/" + job->name); } catch (const std::bad_alloc&) {}
            }
            release_locked(job->held);
        } else if (!ok) {
            for (size_t i = 0; i < entries_.size(); ++i)
                if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
            release_locked(job->held);
            ++stats_.dropped;
        } else {
            // the index switches to the file: header and table as written
            bool indexed = false;
            try {
                std::string why2;
                ReadFd rf(dir_ + "/" + job->name);
                uint64_t file_bytes = 0;
                std::vector<uint64_t> hashes;
                if (rf.fd >= 0 && basalt::platform::file_size(dir_ + "/" + job->name, file_bytes) &&
                    read_index(rf.fd, file_bytes, mine->head, mine->table, hashes, why2)) {
                    mine->bytes = file_bytes;
                    mine->blocks = std::move(job->blocks);
                    mine->check_keys = std::move(job->check_keys);
                    consume_held_locked(job->held);
                    mine->refs = std::move(job->held);
                    mine->job.reset();
                    ++stats_.written;
                    over_said_ = false;
                    queue_said_ = false;
                    stats_.whole_bytes += whole;
                    indexed = true;
                }
            } catch (const std::bad_alloc&) {
                indexed = false;
            }
            if (indexed) drop_previous_locked(*mine, true);   // the replacement landed: the previous copy goes now
            if (!indexed) {
                for (size_t i = 0; i < entries_.size(); ++i)
                    if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
                try { basalt::platform::remove_file(dir_ + "/" + job->name); } catch (const std::bad_alloc&) {}
                release_locked(job->held);
                ++stats_.dropped;
            }
        }
        lk.unlock();
        DirLock dl(*this);   // before mu_ again: the clean-up below runs under the directory's lock
        lk.lock();
        try {
            if (queue_.empty()) gc_locked(0);   // between bursts: the files the writes left behind
            evict_locked();
            unlink_unread_locked();
        } catch (const std::bad_alloc&) {}
        basalt::platform::unlock_file(writer_lock_);
        lk.unlock();
        job.reset();   // its image's RAM is free before a flush returns
        lk.lock();
        busy_ = false;
        idle_.notify_all();
    }
}

// Writes `job` from `src`; false with the reason when the volume is short of room or the write failed.
// `background` (the writer thread) queues behind a slow legitimate writer instead of abandoning the job;
// a write() on a request thread keeps the single bound.
bool ConversationStore::write_now(Job& job, const ConversationSource& src, uint64_t& wrote, uint64_t& whole,
                                  std::string& why, std::string* staged, bool background,
                                  const std::function<void()>& progress) {
    const uint64_t free_bytes = basalt::platform::disk_free_bytes(dir_);
    if (free_bytes >= kSpaceFloor && job.bytes <= free_bytes - kSpaceFloor)
        return write_job(job, src, wrote, whole, why, staged, background, progress);
    char text[512];
    std::snprintf(text, sizeof text, "%s has %.1f GiB free, not written (%.1f GiB image, %.0f GiB kept free)",
                  dir_.c_str(), (double) free_bytes / 1073741824.0, (double) job.bytes / 1073741824.0,
                  (double) kSpaceFloor / 1073741824.0);
    why = text;
    return false;
}

// `staged`: the conversation file is left written under a temporary name, given there, for the caller to put in place.
bool ConversationStore::write_job(Job& job, const ConversationSource& img, uint64_t& wrote, uint64_t& whole,
                                  std::string& error, std::string* staged, bool background,
                                  const std::function<void()>& progress) {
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
    // One process writes at a time: from here until the index has the conversation (the caller then lets go), no other
    // removes a file this one finds there.  Both locks are taken before mu_: a holder that does not let go costs
    // this write, never a mutex held through the wait.  The writer thread parks behind a slow legitimate writer
    // (re-checking the job is still wanted) instead of abandoning it at the bound; a request thread keeps it.
    basalt::platform::FileLock taken;
    if (!basalt::platform::lock_file_within(dir_ + "/" + kWriterName, kWriterLockWaitMs, taken, progress)) {
        // Only real contention is worth waiting out again: a permanent error (the lock path is a directory, say)
        // fails identically on every retry, so the writer fails the job at once and keeps the stored snapshot
        // instead of spinning a core or parking behind it.
        while (background && basalt::platform::lock_failed_on_contention()) {
            std::unique_lock<std::mutex> lk(mu_);
            const bool wanted = !stop_ && std::any_of(entries_.begin(), entries_.end(),
                                                      [&](const auto& e) { return e->job.get() == &job; });
            if (!wanted) break;
            lk.unlock();
            if (!basalt::platform::lock_file_within(dir_ + "/" + kWriterName, kWriterLockWaitMs, taken, progress)) {
                if (basalt::platform::lock_failed_on_contention()) continue;
                break;   // turned permanent while waiting: stop, the error below says why
            }
            break;
        }
        if (taken.handle == -1) {
            error = "cannot lock the conversation store for writing: " +
                    basalt::platform::os_error_text((uint32_t) basalt::platform::lock_errno()) + " (" +
                    std::to_string(basalt::platform::lock_waited_ms()) + " ms waited)";
            return false;
        }
    }
    {
        std::optional<DirLock> dl;   // refresh only, as before: the parts below run under the writer lock alone
        int64_t backoff_ms = 100;
        while (true) {
            dl.emplace(*this);
            if (dl->held() || !background) break;
            std::unique_lock<std::mutex> lk(mu_);
            const bool wanted = !stop_ && std::any_of(entries_.begin(), entries_.end(),
                                                      [&](const auto& e) { return e->job.get() == &job; });
            if (!wanted) break;
            lk.unlock();
            // read the failure's kind before the failed lock goes away; a permanent one ends the wait
            if (!basalt::platform::lock_failed_on_contention()) break;
            dl.reset();
            std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
            backoff_ms = std::min<int64_t>(backoff_ms * 2, 1000);
        }
        if (!dl->held()) {
            basalt::platform::unlock_file(taken);
            error = "conversation store: cannot lock the directory: " +
                    basalt::platform::os_error_text((uint32_t) basalt::platform::lock_errno()) + " (" +
                    std::to_string(basalt::platform::lock_waited_ms()) + " ms waited)";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        writer_lock_ = std::move(taken);
        refresh_locked();
    }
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
    int64_t reused_blocks = 0;
    const uint64_t proof_shape = job.proof_gen != 0 ? block_shape_of(img) : 0;
    const uint64_t prefix_seed = adapter_seed(img.adapter);
    Xxh64Stream prefix_stream(prefix_seed);
    for (int64_t b = 0; b < nb; ++b) {
        Srcs srcs;
        const int64_t c0 = b * kBlockCells;
        prefix_stream.update(ids.data() + c0, (size_t) kBlockCells * sizeof(int32_t));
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
        h.prefix_key = key_from_ids_hash(prefix_stream.digest(), (size_t) (c0 + kBlockCells), imgs);
        h.n_kv = (int64_t) img.kv.size();
        h.block_cells = kBlockCells;
        h.position = b;
        uint64_t key = 0;
        bool reused = false;
        if (proof_shape != 0 && job.proof_lease != 0) {
            std::lock_guard<std::mutex> lk(mu_);
            auto lit = ahead_proofs_.find(job.proof_lease);
            if (lit != ahead_proofs_.end() && lit->second.gen == job.proof_gen) {
                auto bit = lit->second.blocks.find(b);
                if (bit != lit->second.blocks.end() && bit->second.prefix_key == h.prefix_key &&
                    bit->second.shape == proof_shape) {
                    auto pit = parts_.find(bit->second.name);
                    if (pit != parts_.end()) {
                        job.held.push_back(bit->second.name);
                        ++pit->second.refs;
                        whole += pit->second.bytes;
                        key = bit->second.name_key;
                        reused = true;
                        ++reused_blocks;
                    }
                }
            }
        }
        if (!reused && !part('b', srcs, h, key)) return false;
        job.blocks.push_back(key);
    }
    if (job.proof_lease != 0 || proof_shape != 0)
        basalt::log::info("basalt serve", "write-behind: turn-end write reused %lld of %lld K/V blocks by generation proof%s",
                          (long long) reused_blocks, (long long) nb,
                          proof_shape == 0 ? " (proof off)" : job.proof_gen == 0 ? " (no proof generation)" : "");
    // the checkpoints' states
    job.check_keys.clear();
    Xxh64Stream ck_stream(prefix_seed);
    size_t ck_hashed = 0;
    for (const ConversationCheckpoint* c : img.checkpoints) {
        Srcs srcs;
        add_state(srcs, state_bytes(*c), 0);
        Header h;
        std::memset(&h, 0, sizeof h);
        h.file_kind = kStateFile;
        if (c->ids.size() >= ck_hashed) {
            ck_stream.update(ids.data() + ck_hashed, (c->ids.size() - ck_hashed) * sizeof(int32_t));
            ck_hashed = c->ids.size();
            h.prefix_key = key_from_ids_hash(ck_stream.digest(), ck_hashed, imgs);
        } else {
            h.prefix_key = key_of(ids.data(), c->ids.size(), imgs, img.adapter);
        }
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
    h.position = (int64_t) img.adapter;
    h.n_ids = n_ids;
    h.n_imgs = (int64_t) imgs.size();
    h.n_checks = (int64_t) img.checkpoints.size();
    h.n_kv = (int64_t) img.kv.size();
    h.block_cells = nb > 0 ? kBlockCells : 0;
    h.n_blocks = nb;
    uint64_t conv_bytes = 0;
    const std::string path = dir_ + "/" + job.name, tmp = temp_path(path);
    if (!write_container(tmp, h, srcs, nullptr, stage, conv_bytes, error)) return false;
    if (staged) {
        *staged = tmp;
    } else {   // placed under the directory's lock: another process's removal sees it or does not run meanwhile
        DirLock dl(*this);   // before mu_, and only when held
        if (!dl.held()) { error = "conversation store: cannot lock the directory"; return false; }
        std::lock_guard<std::mutex> lk(mu_);
        if (!place(tmp, path, error)) return false;
    }
    wrote += conv_bytes;
    whole += conv_bytes;
    return true;
}

}  // namespace basalt::core
