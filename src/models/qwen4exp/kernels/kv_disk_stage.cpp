// src/models/qwen4exp/kernels/kv_disk_stage.cpp - prompt-path staging and async stage flush for KvDiskBacking.
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <future>
#include <vector>

namespace basalt::kernels {

bool KvDiskBacking::write_staged_blocks(int layer, int64_t blk0, int64_t n, std::string& err) {
    LayerState& L = layers_[(size_t) layer];
    if (half_scale_elems_ > 0) {
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = blk0 + i;
            std::memcpy(L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                        h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            std::memcpy(L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                        h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
        }
    }
    if (!file_.write_all(file_offset(layer, blk0), h_stage_codes_, (uint32_t) (n * page_bytes_), err)) {
        latch_error(err);
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.disk_writes += (uint64_t) n;
        counters_.bytes_written += (uint64_t) n * page_bytes_;
        counters_.write_batches += 1;
    }
    return true;
}

bool KvDiskBacking::flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count, void* stream,
                                     std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (count <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in flush_from_stage";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || b0 < 0 || b0 + count > max_blocks_) {
        err = "kv_disk: invalid range in flush_from_stage";
        return false;
    }

    const KvDiskDev dev = dev_for_layer(layer);
    int64_t off = 0;
    while (off < count) {
        const int64_t n = std::min<int64_t>(staging_blocks_, count - off);
        kv_disk_pack_from_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage pack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        if (!write_staged_blocks(layer, b0 + off, n, err)) return false;
        off += n;
    }

    publish_flushed(layer, b0 + count);
    return true;
}

bool KvDiskBacking::wait_async_flush(std::string& err) {
    if (!async_flush_fut_.valid()) return true;
    const bool ok = async_flush_fut_.get();
    if (!ok && err.empty()) err = async_flush_err_;
    async_flush_err_.clear();
    return ok;
}

bool KvDiskBacking::begin_flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count,
                                           void* compute_stream, void* copy_stream, void* ready_ev, void* pack_ev,
                                           std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (count <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_ ||
        !layers_[(size_t) layer].registered || b0 < 0 || b0 + count > max_blocks_) {
        err = "kv_disk: invalid layer or range in begin_flush_from_stage";
        return false;
    }
    auto* const cs = static_cast<cudaStream_t>(compute_stream);
    auto* const copy_s = static_cast<cudaStream_t>(copy_stream);
    auto* const rev = static_cast<cudaEvent_t>(ready_ev);
    auto* const pev = static_cast<cudaEvent_t>(pack_ev);
    if (cs == nullptr || copy_s == nullptr || rev == nullptr || pev == nullptr) {
        err = "kv_disk: null stream or event in begin_flush_from_stage";
        return false;
    }
    if (cudaEventRecord(rev, cs) != cudaSuccess || cudaStreamWaitEvent(copy_s, rev, 0) != cudaSuccess) {
        err = std::string("kv_disk: ordering async stage flush: ") + cudaGetErrorString(cudaGetLastError());
        latch_error(err);
        return false;
    }
    const KvDiskDev dev = dev_for_layer(layer);
    int64_t off = 0;
    while (off + staging_blocks_ < count) {
        const int64_t n = staging_blocks_;
        kv_disk_pack_from_stage(stage, b0 + off, n, dev, copy_s);
        const cudaError_t se = cudaStreamSynchronize(copy_s);
        if (se != cudaSuccess) {
            err = std::string("kv_disk: async stage pack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        if (!write_staged_blocks(layer, b0 + off, n, err)) return false;
        publish_flushed(layer, b0 + off + n);
        off += n;
    }

    const int64_t blk0 = b0 + off;
    const int64_t n = count - off;
    kv_disk_pack_from_stage(stage, blk0, n, dev, copy_s);
    if (cudaEventRecord(pev, copy_s) != cudaSuccess) {
        err = std::string("kv_disk: recording async stage pack: ") + cudaGetErrorString(cudaGetLastError());
        latch_error(err);
        return false;
    }
    int cuda_dev = -1;
    (void) cudaGetDevice(&cuda_dev);
    async_flush_err_.clear();
    async_flush_fut_ = std::async(std::launch::async, [this, cuda_dev, layer, blk0, n, pev]() -> bool {
        if (cuda_dev >= 0) (void) cudaSetDevice(cuda_dev);
        const cudaError_t se = cudaEventSynchronize(pev);
        if (se != cudaSuccess) {
            async_flush_err_ = std::string("kv_disk: async stage pack wait: ") + cudaGetErrorString(se);
            latch_error(async_flush_err_);
            return false;
        }
        if (!write_staged_blocks(layer, blk0, n, async_flush_err_)) return false;
        publish_flushed(layer, blk0 + n);
        return true;
    });
    return true;
}

bool KvDiskBacking::stage_to_device(int layer, const QsaAttnPools& stage, int64_t n_blocks, void* stream,
                                    std::string& err, int64_t first_block) {
    if (!wait_async_flush(err)) return false;
    if (n_blocks <= first_block) return true;
    drain_prefetch();
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in stage_to_device";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || n_blocks > max_blocks_) {
        err = "kv_disk: invalid range in stage_to_device";
        return false;
    }

    const KvDiskDev dev = dev_for_layer(layer);
    const int64_t disk_end = std::min(n_blocks, L.flushed_blocks);
    int64_t off = first_block;
    while (off < disk_end) {
        const int64_t n = std::min<int64_t>(staging_blocks_, disk_end - off);
        if (!file_.read_all(file_offset(layer, off), h_stage_codes_, (uint32_t) (n * page_bytes_), err)) {
            latch_error(err);
            return false;
        }
        if (half_scale_elems_ > 0) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t blk = off + i;
                std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                            L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                            L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        kv_disk_unpack_to_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage unpack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_reads += (uint64_t) n;
            counters_.bytes_read += (uint64_t) n * page_bytes_;
            counters_.read_batches += 1;
        }
        off += n;
    }

    while (off < n_blocks) {
        const int64_t n = std::min<int64_t>(staging_blocks_, n_blocks - off);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = off + i;
            const int64_t slot = blk % ring_blocks_;
            uint8_t* dst = h_stage_codes_ + (size_t) i * page_bytes_;
            std::memcpy(dst, L.ring_k + (size_t) slot * (size_t) half_code_bytes_, (size_t) half_code_bytes_);
            std::memcpy(dst + half_code_bytes_, L.ring_v + (size_t) slot * (size_t) half_code_bytes_,
                        (size_t) half_code_bytes_);
            if (half_scale_elems_ > 0) {
                std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                            L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                            L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        kv_disk_unpack_to_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: ring stage unpack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        off += n;
    }
    return true;
}

bool KvDiskBacking::stage_selected(int layer, const QsaAttnPools& stage, const QsaAttnPools& resident,
                                   int64_t n_blocks, int64_t rows, int64_t cap, const int32_t* ids,
                                   const int32_t* steps, uint32_t* block_mask, void* stream, std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (n_blocks <= 0) return true;
    drain_prefetch();
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_ ||
        !layers_[(size_t) layer].registered || n_blocks > layers_[(size_t) layer].flushed_blocks) {
        err = "kv_disk: invalid layer or range in stage_selected";
        return false;
    }
    // after a failed request the resident map can name slots whose data never arrived
    if (has_error()) {
        err = "kv_disk: an earlier request failed: " + last_error();
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    auto sync = [&](const char* what) {
        const cudaError_t e = cudaStreamSynchronize(cs);
        if (e == cudaSuccess) return true;
        err = std::string("kv_disk: ") + what + ": " + cudaGetErrorString(e);
        latch_error(err);
        return false;
    };
    std::vector<uint32_t> mask((size_t) ((n_blocks + 31) / 32));
    if (!kv_disk_select_blocks(stage, resident, shapes_, n_blocks, rows, cap, ids, steps, block_mask, stream, fmt_) ||
        cudaMemcpyAsync(mask.data(), block_mask, mask.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "kv_disk: selecting the blocks to read";
        latch_error(err);
        return false;
    }
    if (!sync("selected blocks sync")) return false;

    const KvDiskDev dev = dev_for_layer(layer);
    int64_t n = 0;
    auto load = [&]() {
        handle_read_batch((uint32_t) layer, (uint32_t) n);
        if (has_error()) {
            err = last_error();
            return false;
        }
        kv_disk_unpack_selected(stage, n, dev, stream);
        n = 0;
        return sync("selected unpack sync");   // the next batch reuses the staging buffers
    };
    int64_t next = 0;   // the block after the last one listed
    for (size_t w = 0; w < mask.size(); ++w)
        for (uint32_t bits = mask[w]; bits != 0; bits &= bits - 1) {
            const int64_t block = (int64_t) w * 32 + std::countr_zero(bits);
            // the blocks of a short gap are read too: one longer read costs less than two
            if (next == 0 || block - next > kKvDiskMaxGapBlocks) next = block;
            for (; next <= block; ++next) {
                h_miss_blocks_[n] = h_miss_slots_[n] = (int32_t) next;
                if (++n == staging_blocks_ && !load()) return false;
            }
        }
    return n == 0 || load();
}

bool KvDiskBacking::copy_tail_block_to_ring(int layer, const QsaAttnPools& stage, int64_t block_id, void* stream,
                                            std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in copy_tail_block_to_ring";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || block_id < 0 || block_id >= max_blocks_) {
        err = "kv_disk: invalid block in copy_tail_block_to_ring";
        return false;
    }
    const KvDiskDev dev = dev_for_layer(layer);
    kv_disk_pack_from_stage(stage, block_id, 1, dev, stream);
    const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    if (se != cudaSuccess) {
        err = std::string("kv_disk: tail pack sync: ") + cudaGetErrorString(se);
        latch_error(err);
        return false;
    }
    const int64_t slot = block_id % ring_blocks_;
    std::memcpy(L.ring_k + (size_t) slot * (size_t) half_code_bytes_, h_stage_codes_, (size_t) half_code_bytes_);
    std::memcpy(L.ring_v + (size_t) slot * (size_t) half_code_bytes_, h_stage_codes_ + half_code_bytes_,
                (size_t) half_code_bytes_);
    if (half_scale_elems_ > 0) {
        std::memcpy(L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, h_stage_scales_, (size_t) half_scale_bytes_);
        std::memcpy(L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, h_stage_scales_ + half_scale_elems_,
                    (size_t) half_scale_bytes_);
    }
    return true;
}

}  // namespace basalt::kernels
