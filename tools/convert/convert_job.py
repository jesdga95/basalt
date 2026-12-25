"""What every conversion path shares: the output job and its dry-run writer, a source's fingerprint, die()."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import BinaryIO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, gguf_reader, tokenizer
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, ModelWriter, Stream, split_journal  # noqa: E402


FINGERPRINT_BYTES = 64 << 20
MTP_LAYER_SECTIONS = ("mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/experts.layout")


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def attachment_target(pack: Path) -> tuple[ModelFile, dict]:
    """Verify the single-file pack's metadata before staging a drafter. The writer rechecks it under lock."""
    journal = Path(split_journal(str(pack)))
    hint = (f"{pack}: finish the active split or rerun tools/resplit.py with --in-place "
            "and the original arguments to resume it")
    if journal.exists():
        die(hint)
    if not pack.is_file():
        die(f"missing input: {pack}")
    try:
        model = ModelFile(str(pack), one_file=True)
        raw = model.read("meta")
        if hashlib.sha256(raw).digest() != model.sections["meta"][2]:
            raise ValueError("section meta does not match its SHA-256")
        meta = json.loads(raw)
        if not isinstance(meta, dict):
            die(f"{pack}: invalid pack metadata")
        return model, meta
    except (ValueError, KeyError, OSError, struct.error) as e:
        # A splitter may have started moving sections since the journal check.
        die(hint if journal.exists() else f"cannot read {pack}: {e}")


# ------------------------------------------------------------------ helpers
def _fingerprint(stream: BinaryIO, size: int) -> str:
    h = hashlib.sha256()
    stream.seek(0)
    h.update(stream.read(FINGERPRINT_BYTES))
    stream.seek(max(0, size - FINGERPRINT_BYTES))
    h.update(stream.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def fingerprint(path: Path) -> str:
    """SHA-256 over the first and last 64 MiB and the size."""
    with path.open("rb") as f:
        return _fingerprint(f, os.fstat(f.fileno()).st_size)


def source_record(path: Path, *, stream: BinaryIO | None = None) -> dict:
    with (path.open("rb") if stream is None else nullcontext(stream)) as f:
        size = os.fstat(f.fileno()).st_size
        return {"path": path.name, "size": size, "fingerprint_sha256_first_last_64mib_and_size": _fingerprint(f, size)}


def checked_source(path: Path, label: str, inspect, *, dry: bool = False) -> tuple[dict, bytes | None]:
    """Read metadata and the copy digest from the same open file. Dry runs only need the metadata."""
    def stamp(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    with path.open("rb") as f:
        before = stamp(os.fstat(f.fileno()))
        record = inspect(f)
        digest = None
        if not dry:
            f.seek(0)
            digest = hashlib.file_digest(f, "sha256").digest()
        if stamp(os.fstat(f.fileno())) != before or stamp(path.stat()) != before:
            raise ValueError(f"{path}: {label} input changed during preflight")
    return record, digest


# ------------------------------------------------------------------ the conversion
class DryWriter:
    """ModelWriter's interface without writing: sections get the offsets and sizes a real build would give them."""

    def __init__(self):
        self.pos = 64 << 10
        self.entries: list[tuple[str, int, int, bytes]] = []

    def _start(self, name):
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        self.pos = (self.pos + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN
        return self.pos

    def add_size(self, name, size):
        off = self._start(name)
        self.pos = off + size
        self.entries.append((name, off, size, b""))
        return size

    def add_bytes(self, name, data):
        self.add_size(name, len(data))

    def add_file(self, name, src, offset=0, size=None):
        self.add_size(name, os.path.getsize(src) - offset if size is None else size)

    def add_chunks(self, name, chunks):
        return self.add_size(name, sum(len(b) for b in chunks))

    def add_parts(self, name, parts, align=TENSOR_ALIGN):
        pos, offsets = 0, []
        for part in parts:
            pos += (-pos) % align
            offsets.append(pos)
            pos += len(part) if isinstance(part, (bytes, bytearray)) else part.size if isinstance(part, Stream) else part[2]
        self.add_size(name, pos)
        return offsets

    def close(self):
        pass


class Job:
    def __init__(self, writer: ModelWriter):
        self.w = writer
        self.rows: list[tuple[str, int]] = []
        self.t0 = time.time()
        self.dry = isinstance(writer, DryWriter)
        self.index: dict[str, bytes] = {}        # a dry run's dense indexes: the hc8 section's size comes from them

    def _report(self, name, nbytes, secs):
        mbs = nbytes / (1 << 20) / secs if secs > 0 else float("inf")
        print(f"  {name:<44} {nbytes / (1 << 30):9.3f} GiB {mbs:9.0f} MB/s", flush=True)
        self.rows.append((name, nbytes))

    def bytes(self, name, data: bytes):
        t = time.time()
        self.w.add_bytes(name, data)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            self.index[name] = data
        self._report(name, len(data), time.time() - t)

    def file(self, name, src, offset=0, size=None):
        t = time.time()
        self.w.add_file(name, str(src), offset, size)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            with open(src, "rb") as f:
                f.seek(offset)
                self.index[name] = f.read() if size is None else f.read(size)
        self._report(name, self.w.entries[-1][2], time.time() - t)

    def chunks(self, name, chunks, size=None):
        t = time.time()
        n = self.w.add_size(name, size) if size is not None and self.dry else self.w.add_chunks(name, chunks)
        self._report(name, n, time.time() - t)

    def hc8(self):
        """The `hc8` section, from the `dense` and `mtp/dense` sections already written."""
        t = time.time()
        if self.dry:
            try:
                n = self.w.add_size("hc8", H.size(self.index["dense.index"], self.index.get("mtp/dense.index")))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
            self._report("hc8", n, time.time() - t)
            return
        self.w.f.flush()
        at = {e[0]: (e[1], e[2]) for e in self.w.entries}
        with open(self.w.path, "rb") as f:
            def read(name, off, size):
                f.seek(at[name][0] + off)
                return f.read(size)
            whole = lambda n: read(n, 0, at[n][1]) if n in at else None
            try:
                data = H.section(read, whole("dense.index"), whole("mtp/dense.index"))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
        self.w.add_bytes("hc8", data)
        self._report("hc8", len(data), time.time() - t)


def mtp_lost_matrices(base: ModelFile, base_meta: dict) -> list[str]:
    """The MTP layer's hyper-connection matrices BASE holds only in hc_fp8 (a --one-copy pack strips them from mtp/dense),
    which --sections-from does not copy: without them the MTP layer cannot run."""
    fp8 = (base_meta.get("hc_fp8") or {}).get("tensors") or {}
    if not fp8 or "mtp/dense.index" not in base.sections:
        return []
    have = {"mtp." + n for n in H._dense_rows(base.read("mtp/dense.index").decode("utf-8"))}
    return sorted(n for n in fp8 if n.startswith("mtp.") and n not in have)


def mtp_lost_note(pack) -> str:
    """The note printed when mtp_lost_matrices is not empty."""
    return (f"note: {pack}'s MTP layer keeps its hyper-connection matrices only in hc_fp8 (a --one-copy pack), which is "
            "not copied: left out; mtp/draft_vocab is copied")
