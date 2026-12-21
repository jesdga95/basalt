// src/models/mistral5/engram_graft.cpp - GPU runtime, PleReader lookup, and staging for Mistral 5 Engram grafts.
#include "models/mistral5/engram_graft.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <fstream>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace pq8 = basalt::prefill::q8;

namespace {

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        err = "cannot size " + path;
        return false;
    }
    out.resize((size_t) sz);
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "cannot read " + path;
        return false;
    }
    return true;
}

size_t q8_1_bytes(int rows, int cols) { return (size_t) rows * (size_t) (cols / 32) * 36; }

}  // namespace

EngramGraft::~EngramGraft() {
    reader_.close();
    for (void* ev : ring_ev_)
        if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
    for (void* p : dev_bufs_)
        if (p) cudaFree(p);
    for (void* p : host_pinned_)
        if (p) cudaFreeHost(p);
}

int EngramGraft::slot_for_layer(int layer) const {
    for (int e = 0; e < meta_.n_slots && e < kEngramMaxSlots; ++e) {
        if (meta_.ple_layers[e] == layer && slot_[e].loaded) return e;
    }
    return -1;
}

bool EngramGraft::init(const std::string& path, const Pack& pack, int max_batch_rows, std::string& err) {
    if (!parse_engram_graft_spec(path, spec_, err) ||
        !load_engram_graft_meta(spec_.meta_json, spec_.token_map, meta_, err) ||
        !load_recipient_tokenizer(pack.file, nano_tok_, err) ||
        !load_donor_tokenizer(spec_.donor_vocab, donor_tok_, err)) {
        return false;
    }
    n_embd_ = pack.geo.n_embd;
    img_token_ = pack.geo.vision ? pack.geo.img_token : -1;
    const int row_dim = meta_.row_dim();
    const int64_t kv_rows = (int64_t) (kStreams + 1) * n_embd_;

    // Open donor Engram table through PleReader (O_DIRECT + bounded row cache, or full RAM table).
    if (spec_.ram_table) {
        std::vector<uint8_t> raw;
        if (!read_file_bytes(spec_.engram_file, raw, err)) return false;
        const uint64_t need = meta_.data_offset + meta_.n_rows * (uint64_t) meta_.row_bytes;
        if (raw.size() < need) {
            err = spec_.engram_file + ": truncated Engram table";
            return false;
        }
        ram_table_.assign(raw.begin() + (ptrdiff_t) meta_.data_offset, raw.begin() + (ptrdiff_t) need);
        if (!reader_.open_ram(ram_table_.data(), meta_.n_rows, err, meta_.row_bytes)) return false;
        host_bytes_ += ram_table_.size();
    } else {
        if (!reader_.open(spec_.engram_file, meta_.data_offset, meta_.n_rows, 256, spec_.cache_rows, err, meta_.row_bytes)) {
            return false;
        }
        reader_.set_keepalive(250.0, 30.0);
        host_bytes_ += spec_.cache_rows * (uint64_t) meta_.row_bytes;
    }

    auto d_alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        dev_bufs_.push_back(p);
        dev_bytes_ += bytes;
        return p;
    };
    auto h_alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMallocHost(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        host_pinned_.push_back(p);
        host_bytes_ += bytes;
        return p;
    };

    int loaded_slots = 0;
    for (int e = 0; e < meta_.n_slots && e < kEngramMaxSlots; ++e) {
        if (spec_.kv_bin[e].empty() || spec_.gate_bin[e].empty()) continue;
        std::vector<uint8_t> kv_f16, gate_f32;
        if (!read_file_bytes(spec_.kv_bin[e], kv_f16, err) || !read_file_bytes(spec_.gate_bin[e], gate_f32, err)) {
            return false;
        }
        const size_t expect_kv = (size_t) kv_rows * (size_t) row_dim * 2;
        const size_t expect_gate = (size_t) kStreams * (size_t) n_embd_ * 4;
        if (kv_f16.size() != expect_kv) {
            err = spec_.kv_bin[e] + ": expected " + std::to_string(expect_kv) + " bytes, got " + std::to_string(kv_f16.size());
            return false;
        }
        if (gate_f32.size() != expect_gate) {
            err = spec_.gate_bin[e] + ": expected " + std::to_string(expect_gate) + " bytes, got " + std::to_string(gate_f32.size());
            return false;
        }

        const size_t q8_bytes = (size_t) kv_rows * (size_t) (row_dim / 32) * 34;
        std::vector<uint8_t> kv_q8(q8_bytes);
        quantize_f16_to_q8_0(reinterpret_cast<const uint16_t*>(kv_f16.data()), kv_q8.data(), (size_t) kv_rows * (size_t) row_dim);

        SlotWeights& sw = slot_[e];
        sw.w_kv_q8 = d_alloc(q8_bytes);
        sw.w_kv_codes = static_cast<int8_t*>(d_alloc((size_t) kv_rows * (size_t) row_dim));
        sw.w_kv_scales_t = static_cast<uint16_t*>(d_alloc(pq8::scale_plane_bytes(kv_rows, row_dim)));
        sw.w_gate = static_cast<float*>(d_alloc(expect_gate));
        if (!sw.w_kv_q8 || !sw.w_kv_codes || !sw.w_kv_scales_t || !sw.w_gate) {
            err = "out of device memory for Engram graft slot " + std::to_string(e);
            return false;
        }
        if (cudaMemcpy(sw.w_kv_q8, kv_q8.data(), q8_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(sw.w_gate, gate_f32.data(), expect_gate, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cudaMemcpy failed for Engram graft slot " + std::to_string(e);
            return false;
        }
        pq8::from_q8_0(sw.w_kv_q8, 0, kv_rows, row_dim, sw.w_kv_codes, sw.w_kv_scales_t, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "from_q8_0 failed for Engram graft slot " + std::to_string(e);
            return false;
        }
        sw.alpha = spec_.alpha[e];
        sw.tau = spec_.tau[e];
        sw.loaded = true;
        ++loaded_slots;
    }
    if (loaded_slots == 0) {
        err = "--engram-graft: no valid adapter slot was loaded";
        return false;
    }

    // Ring-buffered pinned staging for window and batch decode.
    ring_cap_ = std::max(kRows, max_batch_rows);
    for (int r = 0; r < kRing; ++r) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create CUDA event for Engram graft staging";
            return false;
        }
        ring_ev_[r] = ev;
        h_keep_[r] = static_cast<float*>(h_alloc((size_t) ring_cap_ * 4));
        if (!h_keep_[r]) {
            err = "out of pinned host memory for Engram graft";
            return false;
        }
        for (int e = 0; e < kEngramMaxSlots; ++e) {
            if (!slot_[e].loaded) continue;
            h_rows_[r][e] = static_cast<float*>(h_alloc((size_t) ring_cap_ * (size_t) row_dim * 4));
            if (!h_rows_[r][e]) {
                err = "out of pinned host memory for Engram graft";
                return false;
            }
        }
    }

    // Fixed prompt-tile buffers.
    hp_rows_ = static_cast<float*>(h_alloc((size_t) kEngramPromptTile * (size_t) row_dim * 4));
    hp_keep_ = static_cast<float*>(h_alloc((size_t) kEngramPromptTile * 4));
    dp_rows_ = static_cast<float*>(d_alloc((size_t) kEngramPromptTile * (size_t) row_dim * 4));
    dp_keep_ = static_cast<float*>(d_alloc((size_t) kEngramPromptTile * 4));
    dp_act_ = d_alloc(pq8::act_bytes(kEngramPromptTile, row_dim));
    dp_kv_ = static_cast<float*>(d_alloc((size_t) kEngramPromptTile * (size_t) kv_rows * 4));
    if (!hp_rows_ || !hp_keep_ || !dp_rows_ || !dp_keep_ || !dp_act_ || !dp_kv_) {
        err = "out of memory for Engram graft prompt scratch";
        return false;
    }

    basalt::log::info("basalt mistral5",
                      "engram graft: %d slot%s (layers %d/%d), %llu rows (%s), %.1f MiB VRAM, alpha=[%.2f,%.2f] "
                      "tau=[%.3f,%.3f] smask=[%.1f,%.1f,%.1f] mode=%s%s",
                      loaded_slots, loaded_slots > 1 ? "s" : "", meta_.ple_layers[0], meta_.ple_layers[1],
                      (unsigned long long) meta_.n_rows, spec_.ram_table ? "ram" : "direct",
                      (double) dev_bytes_ / 1048576.0, spec_.alpha[0], spec_.alpha[1], spec_.tau[0], spec_.tau[1],
                      spec_.stream_mask[0], spec_.stream_mask[1], spec_.stream_mask[2],
                      spec_.mode == EngramGraftMode::ShuffledHash ? "shuffled" : "true",
                      spec_.prefill_only ? " prefill-only" : "");
    return true;
}

bool EngramGraft::alloc_work(EngramWork& w, int cap_rows, std::vector<void*>& bufs, std::string& err) const {
    w = EngramWork{};
    w.cap_rows = cap_rows;
    const int row_dim = meta_.row_dim();
    const size_t act_b = std::max(q8_1_bytes(cap_rows, row_dim), pq8::act_bytes(cap_rows, row_dim));
    const size_t kv_b = (size_t) cap_rows * (size_t) (kStreams + 1) * (size_t) n_embd_ * 4;
    auto take = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    w.keep = static_cast<float*>(take((size_t) cap_rows * 4));
    w.q8_1 = take(act_b);
    w.kv = static_cast<float*>(take(kv_b));
    if (!w.keep || !w.q8_1 || !w.kv) {
        err = "out of device memory for Engram graft work buffers";
        return false;
    }
    for (int e = 0; e < kEngramMaxSlots; ++e) {
        if (!slot_[e].loaded) continue;
        w.rows[e] = static_cast<float*>(take((size_t) cap_rows * (size_t) row_dim * 4));
        if (!w.rows[e]) {
            err = "out of device memory for Engram graft row buffer";
            return false;
        }
    }
    return true;
}

bool EngramGraft::bridge_token_rows(const int32_t* hist, int64_t hist_len, const int32_t* cur_tokens, int cur_idx,
                                    int64_t pos0, int slot, int32_t* out_rows, bool& is_dead, std::string& err) {
    is_dead = true;
    const int64_t pos = pos0 + cur_idx;
    if (!cur_tokens || pos < 0) return true;
    const int32_t cur_tok = cur_tokens[cur_idx];
    if (cur_tok < 0 || (size_t) cur_tok >= nano_tok_.vocab_size() || nano_tok_.is_special(cur_tok) ||
        (img_token_ >= 0 && cur_tok == img_token_)) {
        return true;
    }
    // Walk back up to spec_.window_tokens, stopping at the first special/dead token.
    const int W = std::max(1, spec_.window_tokens);
    const int64_t p_min = std::max<int64_t>(0, pos - W + 1);
    auto tok_at = [&](int64_t p) -> int32_t {
        if (p >= pos0) return cur_tokens[(size_t) (p - pos0)];
        if (hist && p >= 0 && p < hist_len) return hist[(size_t) p];
        return -1;
    };
    int64_t start = pos;
    while (start > p_min) {
        const int32_t t = tok_at(start - 1);
        if (t < 0 || (size_t) t >= nano_tok_.vocab_size() || nano_tok_.is_special(t) ||
            (img_token_ >= 0 && t == img_token_)) {
            break;
        }
        --start;
    }
    utf8_scr_.clear();
    for (int64_t p = start; p <= pos; ++p) {
        const int32_t t = tok_at(p);
        if (t >= 0 && (size_t) t < nano_tok_.vocab_size()) {
            const std::string& bytes = nano_tok_.token_bytes(t);
            utf8_scr_.append(bytes.data(), bytes.size());
        }
    }
    if (utf8_scr_.empty()) return true;

    ds_ids_scr_.clear();
    if (!donor_tok_.encode(utf8_scr_, false, {}, {}, ds_ids_scr_, err)) {
        // An un-encodable partial UTF-8 tail is treated as dead rather than aborting generation.
        err.clear();
        return true;
    }
    if (ds_ids_scr_.empty()) return true;
    is_dead = false;
    engram_hash_donor_ids(meta_, slot, ds_ids_scr_.data(), (int) ds_ids_scr_.size(), spec_.mode, spec_.shuffle_seed,
                          out_rows);
    return true;
}

bool EngramGraft::fetch_rows_to_host(const EngramSeg* segs, int n_segs, int total_rows, bool skip_all, int only_slot,
                                     float* h_rows[kEngramMaxSlots], float* h_keep, std::string& err) {
    const int n_cols = meta_.n_cols();
    const int head_dim = meta_.head_dim;
    const int row_dim = meta_.row_dim();
    std::fill(h_keep, h_keep + total_rows, 0.f);
    for (int e = 0; e < kEngramMaxSlots; ++e) {
        if ((only_slot >= 0 && e != only_slot) || !slot_[e].loaded || !h_rows[e]) continue;
        std::fill(h_rows[e], h_rows[e] + (size_t) total_rows * (size_t) row_dim, 0.f);
    }
    if (skip_all) return true;

    int slots[kEngramMaxSlots];
    int n_active = 0;
    for (int e = 0; e < kEngramMaxSlots; ++e) {
        if ((only_slot < 0 || e == only_slot) && slot_[e].loaded && h_rows[e]) slots[n_active++] = e;
    }
    if (n_active == 0) return true;

    rids_scr_.assign((size_t) total_rows * (size_t) n_active * (size_t) n_cols, -1);
    req_rows_scr_.clear();
    req_rows_scr_.reserve((size_t) total_rows * (size_t) n_active * (size_t) n_cols);

    for (int si = 0; si < n_segs; ++si) {
        const EngramSeg& sg = segs[si];
        for (int local = 0; local < sg.rows; ++local) {
            const int r = sg.row0 + local;
            bool dead = true;
            for (int ai = 0; ai < n_active; ++ai) {
                int32_t* dst_ids = rids_scr_.data() + ((size_t) r * (size_t) n_active + (size_t) ai) * (size_t) n_cols;
                if (ai == 0) {
                    if (!bridge_token_rows(sg.hist, sg.hist_len, sg.tokens, sg.tok_offset + local, sg.pos0, slots[ai],
                                           dst_ids, dead, err)) {
                        return false;
                    }
                } else if (!dead) {
                    engram_hash_donor_ids(meta_, slots[ai], ds_ids_scr_.data(), (int) ds_ids_scr_.size(), spec_.mode,
                                          spec_.shuffle_seed, dst_ids);
                }
            }
            if (dead) continue;
            h_keep[r] = 1.f;
            for (int ai = 0; ai < n_active; ++ai) {
                const int32_t* ids = rids_scr_.data() + ((size_t) r * (size_t) n_active + (size_t) ai) * (size_t) n_cols;
                for (int c = 0; c < n_cols; ++c) {
                    const int32_t rid = ids[c];
                    if (rid >= 0 && (uint64_t) rid < meta_.n_rows) req_rows_scr_.push_back((uint32_t) rid);
                }
            }
        }
    }

    if (req_rows_scr_.empty()) return true;
    raw_scr_.resize(req_rows_scr_.size() * (size_t) meta_.row_bytes);
    const ngram::PleReader::Ticket tk = reader_.issue(req_rows_scr_.data(), req_rows_scr_.size(), raw_scr_.data());
    if (!reader_.collect(tk, err)) return false;

    size_t cursor = 0;
    for (int r = 0; r < total_rows; ++r) {
        if (h_keep[r] == 0.f) continue;
        for (int ai = 0; ai < n_active; ++ai) {
            const int e = slots[ai];
            const int32_t* ids = rids_scr_.data() + ((size_t) r * (size_t) n_active + (size_t) ai) * (size_t) n_cols;
            float* out_row = h_rows[e] + (size_t) r * (size_t) row_dim;
            for (int c = 0; c < n_cols; ++c) {
                const int32_t rid = ids[c];
                if (rid >= 0 && (uint64_t) rid < meta_.n_rows) {
                    if (!dequant_engram_row(meta_.ggml_type, head_dim, raw_scr_.data() + cursor * (size_t) meta_.row_bytes,
                                            out_row + (size_t) c * (size_t) head_dim)) {
                        err = "unsupported Engram row type " + std::to_string(meta_.ggml_type);
                        return false;
                    }
                    ++cursor;
                }
            }
        }
    }
    return true;
}

bool EngramGraft::stage_window(EngramWork& w, const EngramSeg* segs, int n_segs, int total_rows, bool is_single_decode,
                               void* stream, std::string& err) {
    if (total_rows <= 0 || total_rows > w.cap_rows || total_rows > ring_cap_) {
        err = "engram graft window row count out of bounds";
        return false;
    }
    const std::lock_guard<std::mutex> lk(mu_);
    const int r = (int) (ring_n_++ % kRing);
    core::window_sync::host_sync(static_cast<cudaEvent_t>(ring_ev_[r]));
    const bool skip_all = spec_.prefill_only && is_single_decode;
    if (!fetch_rows_to_host(segs, n_segs, total_rows, skip_all, -1, h_rows_[r], h_keep_[r], err)) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(w.keep, h_keep_[r], (size_t) total_rows * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        err = "cudaMemcpyAsync failed for Engram keep";
        return false;
    }
    const size_t row_bytes = (size_t) total_rows * (size_t) meta_.row_dim() * 4;
    for (int e = 0; e < kEngramMaxSlots; ++e) {
        if (!slot_[e].loaded) continue;
        if (cudaMemcpyAsync(w.rows[e], h_rows_[r][e], row_bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "cudaMemcpyAsync failed for Engram rows";
            return false;
        }
    }
    cudaEventRecord(static_cast<cudaEvent_t>(ring_ev_[r]), s);
    return true;
}

void EngramGraft::apply_window(const EngramWork& w, int slot, int rows, float rms_eps, float* streams,
                               void* stream) const {
    if (slot < 0 || slot >= kEngramMaxSlots || !slot_[slot].loaded || rows <= 0) return;
    const SlotWeights& sw = slot_[slot];
    const int row_dim = meta_.row_dim();
    const int kv_rows = (kStreams + 1) * n_embd_;
    if (rows <= 8) {
        bk::native_quantize_q8_1(w.rows[slot], w.q8_1, row_dim, rows, stream);
        bk::native_q8_0_mmvq(sw.w_kv_q8, w.q8_1, w.kv, row_dim, kv_rows, rows, stream);
    } else {
        pq8::quantize(w.rows[slot], rows, row_dim, row_dim, w.q8_1, stream);
        pq8::gemm(sw.w_kv_codes, sw.w_kv_scales_t, kv_rows, row_dim, w.q8_1, rows, w.kv, kv_rows, pq8::Epilogue::Store,
                  stream);
    }
    engram_graft_apply(w.kv, sw.w_gate, w.keep, rows, n_embd_, rms_eps, sw.tau, sw.alpha, spec_.stream_mask[0],
                       spec_.stream_mask[1], spec_.stream_mask[2], streams, stream);
    bk::pdl_state().plain = 1;
}

bool EngramGraft::apply_prompt_chunk(int slot, const EngramSeg& seg, float rms_eps, float* streams, void* stream,
                                     std::string& err) {
    if (slot < 0 || slot >= kEngramMaxSlots || !slot_[slot].loaded || seg.rows <= 0 || !seg.tokens) return true;
    const std::lock_guard<std::mutex> lk(mu_);
    const SlotWeights& sw = slot_[slot];
    const int row_dim = meta_.row_dim();
    const int kv_rows = (kStreams + 1) * n_embd_;
    const auto s = static_cast<cudaStream_t>(stream);

    float* h_ptrs[kEngramMaxSlots] = {};
    h_ptrs[slot] = hp_rows_;

    for (int t0 = 0; t0 < seg.rows; t0 += kEngramPromptTile) {
        const int tn = std::min(kEngramPromptTile, seg.rows - t0);
        if (t0 > 0 && cudaStreamSynchronize(s) != cudaSuccess) {
            err = "cudaStreamSynchronize failed during Engram prompt tile";
            return false;
        }
        EngramSeg tile = seg;
        tile.tok_offset = seg.tok_offset + t0;
        tile.row0 = 0;
        tile.rows = tn;
        if (!fetch_rows_to_host(&tile, 1, tn, false, slot, h_ptrs, hp_keep_, err)) return false;
        if (cudaMemcpyAsync(dp_rows_, hp_rows_, (size_t) tn * (size_t) row_dim * 4, cudaMemcpyHostToDevice, s) !=
                cudaSuccess ||
            cudaMemcpyAsync(dp_keep_, hp_keep_, (size_t) tn * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "cudaMemcpyAsync failed for Engram prompt tile";
            return false;
        }
        pq8::quantize(dp_rows_, tn, row_dim, row_dim, dp_act_, stream);
        pq8::gemm(sw.w_kv_codes, sw.w_kv_scales_t, kv_rows, row_dim, dp_act_, tn, dp_kv_, kv_rows, pq8::Epilogue::Store,
                  stream);
        engram_graft_apply(dp_kv_, sw.w_gate, dp_keep_, tn, n_embd_, rms_eps, sw.tau, sw.alpha, spec_.stream_mask[0],
                           spec_.stream_mask[1], spec_.stream_mask[2],
                           streams + (size_t) t0 * kStreams * (size_t) n_embd_, stream);
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = "cudaStreamSynchronize failed after Engram prompt chunk";
        return false;
    }
    bk::pdl_state().plain = 1;
    return true;
}

}  // namespace basalt::models::mistral5
