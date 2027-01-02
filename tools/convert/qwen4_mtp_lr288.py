"""tools/convert/qwen4_mtp_lr288.py - Convert official MTP GGUF (MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf) to rt-lr288-v2 for the TP2 split engine.

Usage:
  python3 tools/convert/qwen4_mtp_lr288.py \
      --gguf /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
      --out /path/to/mtp-bf16/rt-lr288-v2 \
      --vocab /path/to/existing/draft_vocab.bin
"""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import gguf_lib  # noqa: E402

gguf = gguf_lib()
Q = gguf.GGMLQuantizationType

H, FF, NE = 2048, 512, 256
ALIGN = 256


def deq_q8_0(raw: bytes, nrows: int, cols: int) -> np.ndarray:
    arr = np.frombuffer(raw, np.uint8).reshape(nrows, cols // 32, 34)
    d = np.ascontiguousarray(arr[:, :, 0:2]).view("<f2").reshape(nrows, cols // 32).astype(np.float32)
    q = arr[:, :, 2:].view(np.int8).astype(np.float32)
    return (q * d[:, :, None]).reshape(nrows * cols)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="official MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
    ap.add_argument("--out", required=True, help="output runtime dir (e.g. mtp-bf16/rt-lr288-v2)")
    ap.add_argument("--lr", type=int, default=288, help="HC low_rank to pad to (default 288)")
    ap.add_argument("--vocab", default=None, help="optional draft_vocab.bin to copy into output dir")
    ap.add_argument("--plus-one-norms", action="store_true",
                    help="only for old 12-04 pre-w-1 MTP checkpoints; do NOT set for 12-07+ official MTP GGUF")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tools_dir = Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory(prefix="mtp_rt_") as tmp:
        rt_dir = Path(tmp) / "rt"
        cmd = [sys.executable, str(tools_dir / "mtp_qwen4_rt.py"),
               "--gguf", a.gguf, "--out", str(rt_dir), "--no-emb-head"]
        if a.plus_one_norms:
            cmd.append("--plus-one-norms")
        subprocess.check_call(cmd)

        lines = [ln.split() for ln in (rt_dir / "dense.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        new_lines, off = [], 0
        with open(rt_dir / "dense.bin", "rb") as src, open(out / "dense.bin", "wb") as dst:
            for name, kind, rows_s, cols_s, o_s, nb_s in lines:
                rows, cols, o, nb = int(rows_s), int(cols_s), int(o_s), int(nb_s)
                src.seek(o)
                raw = src.read(nb)
                if name.endswith("input_mix_weight_down.weight") and rows < a.lr:
                    raw = raw + b"\0" * ((a.lr - rows) * cols * 2)
                    rows = a.lr
                elif name.endswith("input_mix_weight_up.weight") and cols < a.lr:
                    row_b = cols * 2
                    pad_b = b"\0" * ((a.lr - cols) * 2)
                    raw = b"".join([raw[i * row_b:(i + 1) * row_b] + pad_b for i in range(rows)])
                    cols = a.lr
                pad = (-off) % ALIGN
                if pad:
                    dst.write(b"\0" * pad)
                    off += pad
                dst.write(raw)
                new_lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
                off += len(raw)
        (out / "dense.txt").write_text("\n".join(new_lines) + "\n", encoding="utf-8")

        gu_q8, d_q8 = (H // 32) * 34, (FF // 32) * 34
        blob = 2 * FF * gu_q8 + H * d_q8
        gu_q4, d_q4 = (H // 32) * 18, (FF // 32) * 18
        gate = bytearray(NE * FF * gu_q4)
        up = bytearray(NE * FF * gu_q4)
        down = bytearray(NE * H * d_q4)
        with open(rt_dir / "experts.bin", "rb") as f:
            for e in range(NE):
                b = f.read(blob)
                if len(b) != blob:
                    raise SystemExit(f"short read at expert {e}")
                for k, (nrows, cols, buf, row4) in enumerate((
                        (FF, H, gate, gu_q4), (FF, H, up, gu_q4), (H, FF, down, d_q4))):
                    chunk = b[k * FF * gu_q8:(k + 1) * FF * gu_q8] if k < 2 else b[k * FF * gu_q8:]
                    x = deq_q8_0(chunk, nrows, cols)
                    q4 = gguf.quants.quantize(np.ascontiguousarray(x, dtype=np.float32), Q.Q4_0)
                    buf[e * nrows * row4:(e + 1) * nrows * row4] = np.asarray(q4).tobytes()
        with open(out / "experts-q4_0.bin", "wb") as f:
            f.write(gate)
            f.write(up)
            f.write(down)

        shutil.copy2(rt_dir / "experts.txt", out / "experts.txt")
        if a.vocab and os.path.exists(a.vocab):
            shutil.copy2(a.vocab, out / "draft_vocab.bin")
        print(f"wrote {out}: dense.bin {os.path.getsize(out / 'dense.bin')} B, "
              f"experts-q4_0.bin {os.path.getsize(out / 'experts-q4_0.bin')} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
