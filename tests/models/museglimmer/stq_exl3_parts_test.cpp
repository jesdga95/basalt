// tests/models/museglimmer/stq_exl3_parts_test.cpp - CPU-only checks for dense EXL3 per-part suh (n_parts=4 attn_qgkv):
//   (a) StqDenseMat::slot_of maps every 32-row band-pair start and every 64-row prompt tile start to the right part;
//   (b) StqMat::suh_part(i) / suh() / svh() offsets carry n_parts (blob = trellis | 4*K suh fp16 | rows svh fp16);
//   (c) the loader predicate dense_exl3_parts_error requires n_parts=4 for attn_qgkv and n_parts=1 for others;
//   (d) concatenated svh rows line up per part (index arithmetic of part rows and svh[rows]).
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"
#include "basalt/kernels/stq_dense.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {
int g_failures = 0;
int g_checks = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}
int part_of_row(int row, const int part_end[4]) {
    for (int i = 0; i < 4; ++i)
        if (part_end[i] > row) return i;
    return -1;
}
}  // namespace

int main() {
    const int64_t E = 6656, qd = 4096, kd = 256, rows = 2 * qd + 2 * kd, K = E;
    const int want_end[4] = {4096, 8192, 8448, 8704};

    // (c) + (d) loader predicate and part-end derivation.
    check(mg::dense_exl3_is_qgkv("blk.0.attn_qgkv.weight"), "blk.0.attn_qgkv.weight is qgkv");
    check(!mg::dense_exl3_is_qgkv("blk.0.attn_output.weight"), "attn_output is not qgkv");
    check(mg::dense_exl3_parts_error("blk.3.attn_qgkv.weight", 4, rows, K, E, qd, kd).empty(),
          "qgkv n_parts=4 accepted");
    check(!mg::dense_exl3_parts_error("blk.3.attn_qgkv.weight", 1, rows, K, E, qd, kd).empty(),
          "qgkv n_parts=1 rejected");
    check(!mg::dense_exl3_parts_error("blk.3.attn_qgkv.weight", 2, rows, K, E, qd, kd).empty(),
          "qgkv n_parts=2 rejected");
    check(!mg::dense_exl3_parts_error("blk.3.attn_qgkv.weight", 4, rows - 128, K, E, qd, kd).empty(),
          "qgkv rows != 2*qd+2*kd rejected");
    check(!mg::dense_exl3_parts_error("blk.3.attn_qgkv.weight", 4, rows, K + 128, E, qd, kd).empty(),
          "qgkv K != E rejected");
    check(!mg::dense_exl3_parts_error("blk.3.attn_qgkv.weight", 4, 2 * qd + 2 * 128, K, E, qd, 128).empty(),
          "qgkv odd n_kv (kd=128, part boundary 128 mod 256) rejected: the 256-row TMA prompt tile is one slot");
    check(mg::dense_exl3_parts_error("blk.3.attn_qgkv.weight", 4, rows, K, E, qd, kd).empty() && kd % 256 == 0,
          "qgkv kd=256 (boundaries 4096/8192/8448/8704, all multiples of 256) accepted");
    check(mg::dense_exl3_parts_error("blk.3.attn_output.weight", 1, E, qd, E, qd, kd).empty(),
          "attn_output n_parts=1 accepted");
    check(!mg::dense_exl3_parts_error("blk.3.attn_output.weight", 4, E, qd, E, qd, kd).empty(),
          "attn_output n_parts=4 rejected");
    check(mg::dense_exl3_parts_error("blk.3.ffn_gate.weight", 1, 19968, E, E, qd, kd).empty(),
          "ffn_gate n_parts=1 accepted");
    check(!mg::dense_exl3_parts_error("blk.3.ffn_down.weight", 4, E, 19968, E, qd, kd).empty(),
          "ffn_down n_parts=4 rejected");
    int ends[4] = {};
    mg::dense_exl3_part_ends("blk.0.attn_qgkv.weight", 4, rows, qd, kd, ends);
    check(ends[0] == want_end[0] && ends[1] == want_end[1] && ends[2] == want_end[2] && ends[3] == want_end[3],
          "qgkv part_end == {4096, 8192, 8448, 8704}");
    mg::dense_exl3_part_ends("blk.0.ffn_gate.weight", 1, 19968, qd, kd, ends);
    check(ends[0] == 19968 && ends[1] == 0 && ends[2] == 0 && ends[3] == 0, "single part_end == {rows}");

    // (a) StqDenseMat slot_of over every band-pair (32-row) start and every prompt tile (64-row) start.
    mg::StqDenseMat m;
    m.rows = rows;
    m.K = K;
    m.k2 = 12;
    m.n_parts = 4;
    for (int i = 0; i < 4; ++i) m.part_end[i] = want_end[i];
    check(m.slots() == 4, "slots() == 4 for n_parts=4");
    bool band_ok = true, tile_ok = true;
    for (int64_t r0 = 0; r0 < rows; r0 += 32) {
        if (m.slot_of((int) r0) != part_of_row((int) r0, want_end)) band_ok = false;
        if (m.slot_of((int) r0 + 31) != m.slot_of((int) r0)) band_ok = false;   // band never straddles a part
    }
    for (int64_t r0 = 0; r0 < rows; r0 += 64) {
        if (m.slot_of((int) r0) != part_of_row((int) r0, want_end)) tile_ok = false;
        if (m.slot_of((int) r0 + 63) != m.slot_of((int) r0)) tile_ok = false;   // tile never straddles a part
    }
    check(band_ok, "slot_of maps every 32-row band-pair start (and end) to q/gate/k/v");
    check(tile_ok, "slot_of maps every 64-row prompt tile start (and end) to q/gate/k/v");
    check(m.slot_of(0) == 0 && m.slot_of(4064) == 0, "q rows 0..4095 -> slot 0");
    check(m.slot_of(4096) == 1 && m.slot_of(8160) == 1, "attn-gate rows 4096..8191 -> slot 1");
    check(m.slot_of(8192) == 2 && m.slot_of(8416) == 2, "k rows 8192..8447 -> slot 2");
    check(m.slot_of(8448) == 3 && m.slot_of(8672) == 3, "v rows 8448..8703 -> slot 3");
    mg::StqDenseMat s;
    s.rows = E;
    s.part_end[0] = (int) E;
    check(s.slots() == 1 && s.slot_of(0) == 0 && s.slot_of((int) E - 1) == 0, "n_parts=1: slots 1, slot_of 0");

    // (b) StqMat blob offsets with n_parts (trellis | n_parts*K suh fp16 | rows svh fp16).
    const int k2 = 12;
    const uint64_t trellis_bytes = (uint64_t) rows * (uint64_t) K * (uint64_t) k2 / 16;
    const uint64_t blob_bytes = mg::dense_exl3_blob_bytes(rows, K, k2, 4);
    check(blob_bytes == trellis_bytes + 2 * (4 * (uint64_t) K + (uint64_t) rows), "blob_bytes with n_parts=4");
    std::vector<uint8_t> blob((size_t) blob_bytes, 0);
    // stamp each part's suh[i] = 1000+part and svh[row] = row so pointer arithmetic is checked by value too.
    std::vector<uint16_t> suh4((size_t) (4 * K)), svh((size_t) rows);
    for (int part = 0; part < 4; ++part)
        for (int64_t i = 0; i < K; ++i) suh4[(size_t) (part * K + i)] = (uint16_t) (1000 + part);
    for (int64_t r = 0; r < rows; ++r) svh[(size_t) r] = (uint16_t) r;
    std::memcpy(blob.data() + trellis_bytes, suh4.data(), suh4.size() * 2);
    std::memcpy(blob.data() + trellis_bytes + 2 * 4 * (size_t) K, svh.data(), svh.size() * 2);
    mg::StqMat sm;
    sm.blob = blob.data();
    sm.rows = rows;
    sm.K = K;
    sm.k2 = k2;
    sm.n_parts = 4;
    sm.bytes = blob_bytes;
    bool ptr_ok = sm.trellis() == blob.data() && sm.trellis_bytes() == trellis_bytes;
    bool val_ok = true;
    for (int part = 0; part < 4; ++part) {
        const uint16_t* sp = sm.suh_part(part);
        if (sp != sm.suh() + (size_t) part * (size_t) K) ptr_ok = false;
        if (sp[0] != (uint16_t) (1000 + part) || sp[K - 1] != (uint16_t) (1000 + part)) val_ok = false;
    }
    check(ptr_ok, "suh_part(i) == suh() + i*K fp16");
    check(val_ok, "suh_part(i) reads part i's suh values (q, gate, k, v)");
    check(sm.svh() == (const uint16_t*) (blob.data() + trellis_bytes + 2 * 4 * (uint64_t) K),
          "svh() offset carries n_parts=4");
    check(sm.svh()[0] == 0 && sm.svh()[4096] == 4096 && sm.svh()[rows - 1] == (uint16_t) (rows - 1),
          "svh[rows] concatenates rows across parts");
    mg::StqMat s1;
    const uint64_t b1 = mg::dense_exl3_blob_bytes(E, E, 8, 1);
    std::vector<uint8_t> blob1((size_t) b1, 0);
    s1.blob = blob1.data();
    s1.rows = E;
    s1.K = E;
    s1.k2 = 8;
    check(s1.svh() == (const uint16_t*) (blob1.data() + (uint64_t) E * E * 8 / 16 + 2 * (uint64_t) E),
          "svh() offset for n_parts=1 unchanged");

    // (d) concatenated svh rows line up with each part's row range.
    bool svh_ok = true;
    for (int part = 0; part < 4; ++part) {
        const int r0 = part == 0 ? 0 : want_end[part - 1];
        const int r1 = want_end[part];
        for (int r = r0; r < r1; ++r)
            if (sm.svh()[r] != (uint16_t) r || part_of_row(r, want_end) != part) svh_ok = false;
    }
    check(svh_ok, "svh[row] lies in part_of_row(row)'s range for every row");

    // (e) dense EXL3 lm head (output.weight, type_id 224+k2 = 236, n_parts=1): the packet 1c loader contract.
    {
        const int64_t Vr = 202112, Ep = 6656;
        const int hk2 = 12;
        check(basalt::kernels::cpu::dense_exl3_k2(236) == 12 && basalt::kernels::cpu::dense_exl3_supported(236),
              "type_id 236 is dense EXL3 k2=12 (224+k2)");
        // loader predicate for output.weight (mirrors pack.cpp / model.cpp proj_mat): n_parts == 1 only
        check(mg::dense_exl3_parts_error("output.weight", 1, Vr, Ep, Ep, qd, kd).empty(),
              "output.weight n_parts=1 with vocab rows 202112 accepted");
        check(!mg::dense_exl3_parts_error("output.weight", 4, Vr, Ep, Ep, qd, kd).empty(),
              "output.weight n_parts=4 rejected");
        const uint64_t hb = mg::dense_exl3_blob_bytes(Vr, Ep, hk2, 1);
        const uint64_t htrellis = (uint64_t) Vr * (uint64_t) Ep * (uint64_t) hk2 / 16;
        check(hb == htrellis + 2 * ((uint64_t) Ep + (uint64_t) Vr), "head blob bytes = trellis + suh[K] + svh[rows]");
        {   // TP gate mirror (model.cpp / tp.cpp): a pack whose output.weight is dense EXL3 is refused under --gpu-mode tensor
            mg::Pack pk;
            mg::TensorRef tr;
            tr.name = "output.weight";
            tr.type = 236;
            pk.tensors.emplace("output.weight", tr);
            check(mg::dense_exl3_head_k2(pk) == 12, "dense_exl3_head_k2: output.weight type 236 -> 12 (dense EXL3 head)");
            pk.tensors["output.weight"].type = 45;
            check(mg::dense_exl3_head_k2(pk) == 0, "dense_exl3_head_k2: NVFP4 output.weight type 45 -> 0");
        }
        // synthetic blob of the real head size; stamp suh / svh endpoints to prove offsets dereference at Vr
        std::vector<uint8_t> hblob((size_t) hb, 0);
        const uint16_t send = 0x7b5a, srow = 12345;
        std::memcpy(hblob.data() + htrellis, &send, 2);
        std::memcpy(hblob.data() + htrellis + 2 * (size_t) (Ep - 1), &send, 2);
        std::memcpy(hblob.data() + htrellis + 2 * (size_t) Ep, &srow, 2);
        std::memcpy(hblob.data() + htrellis + 2 * (size_t) (Ep + Vr - 1), &srow, 2);
        mg::StqMat sh;   // what proj_mat sets for a dense EXL3 output.weight
        sh.blob = hblob.data();
        sh.rows = Vr;
        sh.K = Ep;
        sh.k2 = hk2;
        sh.n_parts = 1;
        sh.bytes = hb;
        sh.part_end[0] = (int) Vr;
        check(sh.trellis() == hblob.data() && sh.trellis_bytes() == htrellis, "head trellis offset 0");
        check(sh.suh() == (const uint16_t*) (hblob.data() + htrellis) && sh.suh()[0] == send && sh.suh()[Ep - 1] == send,
              "head suh[K] at trellis end");
        check(sh.svh() == (const uint16_t*) (hblob.data() + htrellis + 2 * (uint64_t) Ep) && sh.svh()[0] == srow &&
              sh.svh()[Vr - 1] == srow, "head svh[rows] after suh");
        const mg::StqDenseMat hd = mg::dense_of(sh);
        check(hd.n_parts == 1 && hd.slots() == 1 && hd.slot_of(0) == 0 && hd.slot_of((int) Vr - 1) == 0,
              "dense_of(head): n_parts 1, slots 1, slot_of 0");
        check(hd.rows == Vr && hd.K == Ep && hd.k2 == hk2 && hd.rate_words() == 96,
              "dense_of(head): rows 202112, K 6656, k2 12, rate_words 96");
        check(hd.trellis == hblob.data() && hd.suh == sh.suh() && hd.svh == sh.svh() && hd.part_end[0] == (int) Vr,
              "dense_of(head): trellis/suh/svh pointers and part_end {rows}");
    }
    // (f) decode scratch for the head: max_out = max(F, QG, vocab_rows), so validate_mat accepts rows == vocab_rows, T <= 64.
    {
        const int64_t Ep = 6656, F = 19968, QG = 8704, Vr = 202112;
        const int64_t max_k = std::max<int64_t>(4 * std::max(Ep, qd), F);
        const int64_t max_out = std::max<int64_t>({F, QG, Vr});
        mg::StqDecodeScratch sc;
        mg::stq_decode_scratch_init(sc, nullptr, 64, max_k, max_out);
        check(sc.max_out == Vr && sc.max_rows == 64 && sc.max_k == max_k,
              "scratch carries max_out=vocab_rows, max_rows=64, max_k=max(4*max(E,qd),F)");
        // validate_mat's conditions (stq_dense.cu) for the head matrix
        const bool valid = Vr > 0 && Ep > 0 && Vr % 128 == 0 && Ep % 128 == 0 && Ep * 1 <= sc.max_k && Vr <= sc.max_out;
        check(valid, "validate_mat predicate accepts the 202112-row head with max_out=vocab_rows");
        bool t_ok = true;
        for (int T : {1, 16, 64}) t_ok = t_ok && T >= 1 && T <= 64 && T <= sc.max_rows;
        check(t_ok, "validate_mat predicate accepts T=1..64 decode windows with the head");
        check(mg::stq_decode_scratch_bytes(64, max_k, max_out) > mg::stq_decode_scratch_bytes(64, max_k, F),
              "scratch bytes grow by the head's vocab rows");
    }
    // (g) dense PAIR1 lm head (output.weight STQ_PAIR1, e.g. the all-PAIR1 STQ-64 stopgap): the one head-dense predicate
    // covers vocab_rows for the PAIR1 arm too (attach_bytes and shared_bytes max_out).
    {
        const int64_t Vr = 202112;
        mg::Pack pk;
        pk.has_stq = true;
        pk.mx8 = false;
        pk.geo.n_layers = 52;
        pk.geo.n_embd = 6656;
        pk.geo.n_ff = 19968;
        pk.geo.n_head = 32;
        pk.geo.n_kv = 2;
        pk.geo.hd = 128;
        pk.geo.window = 2048;
        pk.geo.n_vocab = 202048;
        pk.geo.context_length = 1048576;
        pk.geo.swa.assign(52, true);
        mg::TensorRef tr;
        tr.name = "output.weight";
        tr.type = 212;   // STQ_PAIR1 n=64
        tr.shape = {6656, 202112};
        tr.section = "stq";
        tr.rate_n = 64;
        tr.bytes = mg::stq_pair_blob_bytes(Vr, 6656, 64);
        pk.tensors.emplace("output.weight", tr);
        check(mg::dense_head(pk), "dense_head: STQ_PAIR1 output.weight type 212 is a dense head");
        mg::Pack pk_noh = pk;
        pk_noh.tensors.erase("output.weight");
        check(!mg::dense_head(pk_noh), "dense_head: no output.weight is not a dense head");
        const uint64_t pair1_att = mg::attach_bytes(pk, 0, mg::KvType::F16, 1, false);
        const uint64_t none_att = mg::attach_bytes(pk_noh, 0, mg::KvType::F16, 1, false);
        const uint64_t need = 8ull * (uint64_t) (Vr - 19968);   // inner_u grows 2*R floats per extra output row (R >= 1)
        check(pair1_att > none_att && pair1_att - none_att >= need,
              "attach_bytes with a dense PAIR1 head covers vocab_rows in the decode scratch");
        const uint64_t pair1_shared = mg::shared_bytes(pk.geo, 0, mg::KvType::F16, 1, false, pk.has_stq, pk.mx8, mg::dense_head(pk));
        const uint64_t none_shared = mg::shared_bytes(pk.geo, 0, mg::KvType::F16, 1, false, pk.has_stq, pk.mx8, false);
        check(pair1_shared > none_shared && pair1_shared - none_shared >= need,
              "shared_bytes threaded head_dense covers vocab_rows for a dense PAIR1 head");
    }

    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
