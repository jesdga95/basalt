// src/models/qwen4exp/kernels/kv_disk_snapshot.cpp - bounded-RAM streaming snapshot read/restore for disk-backed KV.
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

#include <algorithm>
#include <cstring>

#include "basalt/platform/memory.hpp"

namespace basalt::kernels {

void KvDiskBacking::invalidate_snapshot_reader() {
    std::lock_guard<std::mutex> lk(snap_mu_);
    weak_reader_.reset();
}

bool KvDiskBacking::drain_for_snapshot(std::string& err) {
    if (!wait_async_flush(err)) return false;
    drain_prefetch();
    return true;
}

KvDiskBacking::SnapshotReader::SnapshotReader(KvDiskBacking& owner) : owner_(owner) {
    cache_cap_blocks_ = 1024;   // matches ConversationStore's 4096-cell block (4 MiB INT8 / 8 MiB FP16)
    const size_t slot_bytes = (size_t) cache_cap_blocks_ * (size_t) owner_.page_bytes_;
    // Cache up to one 4096-cell ConversationStore block per layer (capped at 48 MiB) when RAM headroom allows so the
    // two-pass hash-then-write streaming path avoids re-reading disk blocks on pass two.
    size_t want_slots = 1;
    platform::HostMemory hm;
    if (platform::host_available_memory(hm) && hm.available >= (2560ull << 20)) {
        const size_t cap_by_ram = (size_t) ((48ull << 20) / std::max<size_t>(slot_bytes, 1));
        want_slots = std::max<size_t>(1, std::min<size_t>((size_t) owner_.n_layers_, cap_by_ram));
    }
    slots_.reserve(want_slots);
    for (size_t i = 0; i < want_slots; ++i) {
        uint8_t* p = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(slot_bytes));
        if (p == nullptr) break;
        CacheSlot cs;
        cs.buf = p;
        slots_.push_back(cs);
    }
    if (slots_.empty()) cache_cap_blocks_ = 0;
}

KvDiskBacking::SnapshotReader::~SnapshotReader() {
    for (CacheSlot& cs : slots_) {
        if (cs.buf != nullptr) {
            platform::DirectFile::free_aligned(cs.buf);
            cs.buf = nullptr;
        }
    }
    slots_.clear();
}

bool KvDiskBacking::SnapshotReader::read_part(int layer, int part, uint64_t byte_offset, uint8_t* dst,
                                              uint64_t byte_len, std::string& err) {
    if (byte_len == 0) return true;
    if (dst == nullptr) {
        err = "kv_disk snapshot read: null destination";
        return false;
    }
    if (!owner_.initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= owner_.n_layers_) {
        err = "kv_disk snapshot read: invalid layer";
        return false;
    }
    const LayerState& L = owner_.layers_[(size_t) layer];
    if (!L.registered) {
        err = "kv_disk snapshot read: unregistered layer";
        return false;
    }
    if (part < 0 || part > 3) {
        err = "kv_disk snapshot read: invalid part";
        return false;
    }

    const int64_t flushed = L.flushed_blocks;
    if (part == 2 || part == 3) {
        const uint64_t sb = (uint64_t) owner_.half_scale_bytes_;
        if (sb == 0) {
            err = "kv_disk snapshot read: scales unavailable for this KV format";
            return false;
        }
        const uint64_t limit = (uint64_t) owner_.max_blocks_ * sb;
        if (byte_offset > limit || byte_len > limit - byte_offset) {
            err = "kv_disk snapshot read: scale range out of bounds";
            return false;
        }
        const uint8_t* flushed_base = reinterpret_cast<const uint8_t*>(part == 2 ? L.h_k_scale.data() : L.h_v_scale.data());
        const uint8_t* ring_base = reinterpret_cast<const uint8_t*>(part == 2 ? L.ring_ks : L.ring_vs);
        const uint64_t flushed_bytes = (uint64_t) flushed * sb;
        uint64_t done = 0;
        while (done < byte_len) {
            const uint64_t pos = byte_offset + done;
            if (pos < flushed_bytes) {
                const uint64_t take = std::min<uint64_t>(byte_len - done, flushed_bytes - pos);
                std::memcpy(dst + done, flushed_base + pos, (size_t) take);
                done += take;
            } else {
                const int64_t blk = (int64_t) (pos / sb);
                const uint64_t in_blk = pos % sb;
                const uint64_t take = std::min<uint64_t>(byte_len - done, sb - in_blk);
                const int64_t slot = blk % owner_.ring_blocks_;
                std::memcpy(dst + done, ring_base + (size_t) slot * (size_t) sb + (size_t) in_blk, (size_t) take);
                done += take;
            }
        }
        return true;
    }

    const uint64_t cb = (uint64_t) owner_.half_code_bytes_;
    const uint64_t pb = (uint64_t) owner_.page_bytes_;
    const uint64_t half_off = part == 1 ? cb : 0ull;
    const uint64_t limit = (uint64_t) owner_.max_blocks_ * cb;
    if (byte_offset > limit || byte_len > limit - byte_offset) {
        err = "kv_disk snapshot read: code range out of bounds";
        return false;
    }
    const uint8_t* ring_base = reinterpret_cast<const uint8_t*>(part == 0 ? L.ring_k : L.ring_v);

    std::lock_guard<std::mutex> lk(mu_);
    if (slots_.empty() || cache_cap_blocks_ <= 0) {
        err = "kv_disk snapshot read: aligned cache buffer unavailable";
        return false;
    }

    uint64_t done = 0;
    while (done < byte_len) {
        const uint64_t pos = byte_offset + done;
        const int64_t blk = (int64_t) (pos / cb);
        const uint64_t in_blk = pos % cb;
        const uint64_t take = std::min<uint64_t>(byte_len - done, cb - in_blk);
        if (blk >= flushed) {
            const int64_t slot = blk % owner_.ring_blocks_;
            std::memcpy(dst + done, ring_base + (size_t) slot * (size_t) cb + (size_t) in_blk, (size_t) take);
            done += take;
            continue;
        }
        CacheSlot* hit = nullptr;
        CacheSlot* victim = &slots_[0];
        for (CacheSlot& cs : slots_) {
            if (cs.layer == layer && blk >= cs.blk0 && blk < cs.blk0 + cs.count) {
                hit = &cs;
                break;
            }
            if (cs.layer < 0 || (victim->layer >= 0 && cs.lru < victim->lru)) victim = &cs;
        }
        if (hit == nullptr) {
            const int64_t blk0 = (blk / cache_cap_blocks_) * cache_cap_blocks_;
            const int64_t cnt = std::min<int64_t>(cache_cap_blocks_, flushed - blk0);
            if (!owner_.file_.read_all(owner_.file_offset(layer, blk0), victim->buf, (uint64_t) cnt * pb, err)) {
                victim->layer = -1;
                victim->count = 0;
                return false;
            }
            victim->layer = layer;
            victim->blk0 = blk0;
            victim->count = cnt;
            hit = victim;
        }
        hit->lru = ++lru_clock_;
        const size_t rel = (size_t) (blk - hit->blk0);
        std::memcpy(dst + done, hit->buf + rel * (size_t) pb + (size_t) (half_off + in_blk), (size_t) take);
        done += take;
    }
    return true;
}

std::shared_ptr<KvDiskBacking::SnapshotReader> KvDiskBacking::acquire_snapshot_reader(std::string& err) {
    if (!initialized_.load(std::memory_order_acquire)) {
        err = "kv_disk: backing store not initialized";
        return nullptr;
    }
    if (!drain_for_snapshot(err)) return nullptr;
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (auto existing = weak_reader_.lock()) return existing;
    std::shared_ptr<SnapshotReader> reader(new SnapshotReader(*this));
    if (reader->slots_.empty()) {
        err = "kv_disk snapshot read: failed to allocate aligned read buffer";
        return nullptr;
    }
    weak_reader_ = reader;
    return reader;
}

KvDiskBacking::RestoreSession::RestoreSession(KvDiskBacking& owner, const std::vector<int>& layers,
                                              int64_t upto_cells)
    : owner_(owner), target_layers_(layers), layers_((size_t) owner.n_layers_), upto_cells_(upto_cells) {
    const int64_t page = std::max<int64_t>(owner_.shapes_.page_size, 1);
    total_blocks_ = (upto_cells_ + page - 1) / page;
    complete_blocks_ = upto_cells_ / page;
    has_tail_ = (upto_cells_ % page) != 0;
    // Match ConversationStore's 4096-cell block (1024 blocks INT8 / 512 blocks FP16 = 4 MiB) so each restored block
    // flushes in one contiguous DirectFile write.
    stripe_blocks_ = (owner_.page_bytes_ <= 4096) ? 1024 : 512;
    const size_t stripe_bytes = (size_t) stripe_blocks_ * (size_t) owner_.page_bytes_;
    size_t budget_bytes = 32ull << 20;
    platform::HostMemory hm;
    if (platform::host_available_memory(hm) && hm.available >= (2560ull << 20)) budget_bytes = 48ull << 20;
    max_active_stripes_ = std::max<size_t>(4, budget_bytes / std::max<size_t>(stripe_bytes, 1));
    n_stripes_ = (complete_blocks_ + stripe_blocks_ - 1) / stripe_blocks_;
    for (int l : target_layers_) {
        LayerRestore& LR = layers_[(size_t) l];
        LR.active = true;
        LR.stripes.resize((size_t) n_stripes_);
    }
}

void KvDiskBacking::RestoreSession::free_buffers_locked() {
    for (uint8_t* p : free_bufs_) platform::DirectFile::free_aligned(p);
    free_bufs_.clear();
    for (LayerRestore& LR : layers_) {
        for (Stripe& st : LR.stripes) {
            if (st.buf != nullptr) {
                platform::DirectFile::free_aligned(st.buf);
                st.buf = nullptr;
            }
        }
    }
    total_allocs_ = 0;
}

KvDiskBacking::RestoreSession::~RestoreSession() {
    std::lock_guard<std::mutex> lk(mu_);
    free_buffers_locked();
}

bool KvDiskBacking::RestoreSession::write_scales(int layer, int part, uint64_t byte_offset, const uint8_t* src,
                                                 uint64_t byte_len, std::string& err) {
    const uint64_t sb = (uint64_t) owner_.half_scale_bytes_;
    if (sb == 0) {
        if (byte_len == 0) return true;
        err = "kv_disk snapshot restore: unexpected scale payload for non-INT8 format";
        return false;
    }
    const uint64_t total_bytes = (uint64_t) total_blocks_ * sb;
    if (byte_offset > total_bytes || byte_len > total_bytes - byte_offset) {
        err = "kv_disk snapshot restore: scale write out of bounds";
        return false;
    }
    LayerState& L = owner_.layers_[(size_t) layer];
    uint8_t* scale_base = reinterpret_cast<uint8_t*>(part == 2 ? L.h_k_scale.data() : L.h_v_scale.data());
    uint8_t* ring_base = reinterpret_cast<uint8_t*>(part == 2 ? L.ring_ks : L.ring_vs);
    const uint64_t complete_bytes = (uint64_t) complete_blocks_ * sb;
    uint64_t done = 0;
    while (done < byte_len) {
        const uint64_t pos = byte_offset + done;
        if (pos < complete_bytes) {
            const uint64_t take = std::min<uint64_t>(byte_len - done, complete_bytes - pos);
            std::memcpy(scale_base + pos, src + done, (size_t) take);
            done += take;
        } else {
            const int64_t blk = (int64_t) (pos / sb);
            const uint64_t in_blk = pos % sb;
            const uint64_t take = std::min<uint64_t>(byte_len - done, sb - in_blk);
            const int64_t slot = blk % owner_.ring_blocks_;
            std::memcpy(ring_base + (size_t) slot * (size_t) sb + (size_t) in_blk, src + done, (size_t) take);
            done += take;
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    LayerRestore& LR = layers_[(size_t) layer];
    uint64_t& have = (part == 2) ? LR.ks_have : LR.vs_have;
    if (have + byte_len > total_bytes) {
        err = "kv_disk snapshot restore: overlapping scale payload";
        return false;
    }
    have += byte_len;
    return true;
}

bool KvDiskBacking::RestoreSession::write_codes(int layer, int part, uint64_t byte_offset, const uint8_t* src,
                                                uint64_t byte_len, std::string& err) {
    const uint64_t cb = (uint64_t) owner_.half_code_bytes_;
    const uint64_t pb = (uint64_t) owner_.page_bytes_;
    const uint64_t half_off = part == 1 ? cb : 0ull;
    const uint64_t total_bytes = (uint64_t) total_blocks_ * cb;
    if (byte_offset > total_bytes || byte_len > total_bytes - byte_offset) {
        err = "kv_disk snapshot restore: code write out of bounds";
        return false;
    }
    const uint64_t complete_bytes = (uint64_t) complete_blocks_ * cb;
    const uint64_t stripe_half_bytes = (uint64_t) stripe_blocks_ * cb;
    const size_t stripe_disk_bytes = (size_t) stripe_blocks_ * (size_t) pb;
    LayerState& L = owner_.layers_[(size_t) layer];
    uint8_t* ring_base = reinterpret_cast<uint8_t*>(part == 0 ? L.ring_k : L.ring_v);

    uint64_t done = 0;
    while (done < byte_len) {
        const uint64_t pos = byte_offset + done;
        if (pos >= complete_bytes) {
            // Partial tail block lives in the host circular ring, never pre-flushed to disk.
            const uint64_t in_blk = pos - complete_bytes;
            const uint64_t take = std::min<uint64_t>(byte_len - done, cb - in_blk);
            const int64_t slot = complete_blocks_ % owner_.ring_blocks_;
            std::memcpy(ring_base + (size_t) slot * (size_t) cb + (size_t) in_blk, src + done, (size_t) take);
            {
                std::lock_guard<std::mutex> lk(mu_);
                LayerRestore& LR = layers_[(size_t) layer];
                uint64_t& th = (part == 0) ? LR.tail_k_have : LR.tail_v_have;
                if (th + take > cb) {
                    err = "kv_disk snapshot restore: overlapping tail block payload";
                    return false;
                }
                th += take;
            }
            done += take;
            continue;
        }

        const int64_t s_idx = (int64_t) (pos / stripe_half_bytes);
        const int64_t s0 = s_idx * stripe_blocks_;
        const int64_t s_blks = std::min<int64_t>(stripe_blocks_, complete_blocks_ - s0);
        const uint64_t expect_half = (uint64_t) s_blks * cb;
        const uint64_t stripe_end = (uint64_t) (s0 + s_blks) * cb;
        const uint64_t seg_len = std::min<uint64_t>(byte_len - done, stripe_end - pos);

        uint8_t* work_buf = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            Stripe& st = layers_[(size_t) layer].stripes[(size_t) s_idx];
            cv_.wait(lk, [&] { return !st.io_in_flight; });
            const uint64_t cur_have = (part == 0) ? st.k_have : st.v_have;
            if (st.done || cur_have + seg_len > expect_half) {
                err = "kv_disk snapshot restore: duplicate or out-of-range stripe write";
                return false;
            }
            st.io_in_flight = true;

            while (st.buf == nullptr) {
                uint8_t* acquired = nullptr;
                if (!free_bufs_.empty()) {
                    acquired = free_bufs_.back();
                    free_bufs_.pop_back();
                } else if (total_allocs_ < max_active_stripes_) {
                    ++total_allocs_;
                    lk.unlock();
                    acquired = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(stripe_disk_bytes));
                    if (acquired != nullptr) std::memset(acquired, 0, stripe_disk_bytes);
                    lk.lock();
                    if (acquired == nullptr) {
                        --total_allocs_;
                        st.io_in_flight = false;
                        cv_.notify_all();
                        err = "kv_disk snapshot restore: aligned stripe allocation failed";
                        return false;
                    }
                } else {
                    // Pool at stripe ceiling: spill one idle half-filled stripe to disk and reuse its buffer.
                    int vic_l = -1;
                    int64_t vic_s = -1;
                    bool vic_one_sided = false;
                    uint64_t vic_seq = UINT64_MAX;
                    for (int cl : target_layers_) {
                        const auto& cstripes = layers_[(size_t) cl].stripes;
                        for (int64_t cs = 0; cs < n_stripes_; ++cs) {
                            const Stripe& cand = cstripes[(size_t) cs];
                            if (cand.buf == nullptr || cand.io_in_flight) continue;
                            const int64_t cblks = std::min<int64_t>(stripe_blocks_, complete_blocks_ - cs * stripe_blocks_);
                            const uint64_t cexp = (uint64_t) cblks * cb;
                            const bool one_sided = (cand.k_have == cexp && cand.v_have == 0) ||
                                                   (cand.v_have == cexp && cand.k_have == 0);
                            if (vic_l < 0 || (one_sided && !vic_one_sided) ||
                                (one_sided == vic_one_sided && cand.seq < vic_seq)) {
                                vic_l = cl;
                                vic_s = cs;
                                vic_one_sided = one_sided;
                                vic_seq = cand.seq;
                            }
                        }
                    }
                    if (vic_l < 0) {
                        cv_.wait(lk);
                        continue;
                    }
                    Stripe& vic = layers_[(size_t) vic_l].stripes[(size_t) vic_s];
                    vic.io_in_flight = true;
                    uint8_t* vbuf = vic.buf;
                    vic.buf = nullptr;
                    const int64_t v0 = vic_s * stripe_blocks_;
                    const int64_t vblks = std::min<int64_t>(stripe_blocks_, complete_blocks_ - v0);
                    lk.unlock();
                    std::string spill_err;
                    const bool wok = owner_.file_.write_all(owner_.file_offset(vic_l, v0), vbuf,
                                                            (uint64_t) vblks * pb, spill_err);
                    lk.lock();
                    vic.io_in_flight = false;
                    if (!wok) {
                        free_bufs_.push_back(vbuf);
                        st.io_in_flight = false;
                        cv_.notify_all();
                        err = "kv_disk snapshot restore spill: " + spill_err;
                        return false;
                    }
                    vic.spilled = true;
                    written_blocks_ += (uint64_t) vblks;
                    written_batches_ += 1;
                    cv_.notify_all();
                    acquired = vbuf;
                }

                if (st.spilled) {
                    lk.unlock();
                    std::string reload_err;
                    const bool rok = owner_.file_.read_all(owner_.file_offset(layer, s0), acquired,
                                                           (uint64_t) s_blks * pb, reload_err);
                    lk.lock();
                    if (!rok) {
                        free_bufs_.push_back(acquired);
                        st.io_in_flight = false;
                        cv_.notify_all();
                        err = "kv_disk snapshot restore reload: " + reload_err;
                        return false;
                    }
                    st.spilled = false;
                }
                st.buf = acquired;
            }
            work_buf = st.buf;
        }

        // Copy segment into interleaved [K|V] stripe buffer without holding `mu_`.
        uint64_t copied = 0;
        while (copied < seg_len) {
            const uint64_t cur = pos + copied;
            const int64_t blk = (int64_t) (cur / cb);
            const uint64_t in_blk = cur % cb;
            const uint64_t chunk = std::min<uint64_t>(seg_len - copied, cb - in_blk);
            const size_t rel = (size_t) (blk - s0);
            std::memcpy(work_buf + rel * (size_t) pb + (size_t) (half_off + in_blk), src + done + copied,
                        (size_t) chunk);
            copied += chunk;
        }

        bool flush_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            Stripe& st = layers_[(size_t) layer].stripes[(size_t) s_idx];
            if (part == 0) st.k_have += seg_len;
            else st.v_have += seg_len;
            st.seq = ++clock_;
            if (st.k_have == expect_half && st.v_have == expect_half) {
                st.buf = nullptr;
                flush_now = true;
            } else {
                st.io_in_flight = false;
                cv_.notify_all();
            }
        }

        if (flush_now) {
            std::string werr;
            const bool wok = owner_.file_.write_all(owner_.file_offset(layer, s0), work_buf,
                                                    (uint64_t) s_blks * pb, werr);
            {
                std::lock_guard<std::mutex> lk(mu_);
                Stripe& st = layers_[(size_t) layer].stripes[(size_t) s_idx];
                free_bufs_.push_back(work_buf);
                st.io_in_flight = false;
                if (wok) {
                    st.done = true;
                    written_blocks_ += (uint64_t) s_blks;
                    written_batches_ += 1;
                }
                cv_.notify_all();
            }
            if (!wok) {
                err = "kv_disk snapshot restore write: " + werr;
                return false;
            }
        }

        done += seg_len;
    }
    return true;
}

bool KvDiskBacking::RestoreSession::write_part(int layer, int part, uint64_t byte_offset, const uint8_t* src,
                                               uint64_t byte_len, std::string& err) {
    if (byte_len == 0) return true;
    if (src == nullptr) {
        err = "kv_disk snapshot restore: null source";
        return false;
    }
    if (layer < 0 || layer >= owner_.n_layers_ || !layers_[(size_t) layer].active) {
        err = "kv_disk snapshot restore: invalid or inactive target layer";
        return false;
    }
    if (part == 0 || part == 1) return write_codes(layer, part, byte_offset, src, byte_len, err);
    if (part == 2 || part == 3) return write_scales(layer, part, byte_offset, src, byte_len, err);
    err = "kv_disk snapshot restore: invalid part index";
    return false;
}

bool KvDiskBacking::RestoreSession::finish(std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (finished_) return true;
    const uint64_t cb = (uint64_t) owner_.half_code_bytes_;
    const uint64_t sb = (uint64_t) owner_.half_scale_bytes_;
    const uint64_t expect_scale = (uint64_t) total_blocks_ * sb;

    auto fail = [&](const char* why) {
        free_buffers_locked();
        for (int l : target_layers_) {
            owner_.publish_flushed(l, 0);
            owner_.reset_prefetch_device(l, 0);
        }
        err = std::string("kv_disk snapshot restore: ") + why;
        return false;
    };

    for (int l : target_layers_) {
        const LayerRestore& LR = layers_[(size_t) l];
        for (int64_t s = 0; s < n_stripes_; ++s) {
            if (!LR.stripes[(size_t) s].done) return fail("incomplete K/V code stripe");
        }
        if (has_tail_ && (LR.tail_k_have != cb || LR.tail_v_have != cb)) {
            return fail("incomplete partial tail block");
        }
        if (sb > 0 && (LR.ks_have != expect_scale || LR.vs_have != expect_scale)) {
            return fail("incomplete INT8 K/V scale payload");
        }
    }

    free_buffers_locked();
    for (int l : target_layers_) {
        owner_.publish_flushed(l, complete_blocks_);
        owner_.reset_prefetch_device(l, 0);
    }
    if (written_blocks_ > 0) {
        std::lock_guard<std::mutex> clk(owner_.cnt_mu_);
        owner_.counters_.disk_writes += written_blocks_;
        owner_.counters_.bytes_written += written_blocks_ * (uint64_t) owner_.page_bytes_;
        owner_.counters_.write_batches += written_batches_;
    }
    finished_ = true;
    return true;
}

std::unique_ptr<KvDiskBacking::RestoreSession> KvDiskBacking::begin_snapshot_restore(const std::vector<int>& layers,
                                                                                     int64_t upto_cells,
                                                                                     std::string& err) {
    if (!initialized_.load(std::memory_order_acquire)) {
        err = "kv_disk snapshot restore: backing store not initialized";
        return nullptr;
    }
    if (layers.empty() || upto_cells < 0) {
        err = "kv_disk snapshot restore: invalid layer list or extent";
        return nullptr;
    }
    const int64_t page = std::max<int64_t>(shapes_.page_size, 1);
    const int64_t total_blocks = (upto_cells + page - 1) / page;
    if (total_blocks > max_blocks_) {
        err = "kv_disk snapshot restore: extent exceeds max_blocks";
        return nullptr;
    }
    std::vector<uint8_t> seen((size_t) n_layers_, 0);
    for (int l : layers) {
        if (l < 0 || l >= n_layers_ || !layers_[(size_t) l].registered || seen[(size_t) l]) {
            err = "kv_disk snapshot restore: invalid, unregistered, or duplicate layer";
            return nullptr;
        }
        seen[(size_t) l] = 1;
    }
    if (!drain_for_snapshot(err)) return nullptr;
    invalidate_snapshot_reader();
    std::unique_ptr<RestoreSession> sess(new RestoreSession(*this, layers, upto_cells));

    error_latched_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> elk(err_mu_);
        last_error_.clear();
    }
    if (h_doorbell_ != nullptr) {
        h_doorbell_->active_seq = 0;
        h_doorbell_->miss_count = 0;
        h_doorbell_->ring_count = 0;
        h_doorbell_->failed = 0;
        h_doorbell_->pf_count = 0;
    }
    for (int l : layers) {
        publish_flushed(l, 0);
        reset_prefetch_device(l, 0);
    }
    return sess;
}

}  // namespace basalt::kernels
