"""Read and write the .basalt model file (the layout in include/basalt/core/model_format.hpp).

    w = ModelWriter(path)
    w.add_bytes("meta", json_bytes)
    w.add_file("experts", "/path/experts.bin")        # streamed and hashed while copied
    w.add_chunks("dense", chunk_iterator)             # streamed
    w.close()

    m = ModelFile(path)                               # versions 2 and 3; versions=(1,) for the migration's input
    m.names(); m.section("meta") -> (offset, bytes); m.read("meta") -> bytes; m.verify("dense") -> bool
    m.at("dense") -> (file, offset, bytes)            # the file of the part that holds the section

A pack too large for one file comes in parts, NAME-01.basalt, NAME-02.basalt, ...; ModelFile takes part 1 and finds the
others beside it. `offset` is inside the section's own part file. plan_parts / split_in_place / resplit cut a pack into
parts at section boundaries (tools/resplit.py is their command).

    append_section(path, "name", "/path/source", new_meta, undo_dir)   # no other section moves or changes
    undo_append(path, undo_dir)
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import struct
from contextlib import contextmanager

MAGIC = b"BASALTMF"
VERSION = 3                                    # what a writer writes for a pack in parts
LEGACY_VERSION = 2                             # what a writer writes for a pack of one file
MIGRATION = "tools/migrations/basalt_v1_to_v2.py"
SECTION_ALIGN = 2 << 20
HEADER_BYTES = 64 << 10
TENSOR_ALIGN = 4096                            # inside the `gguf` section
HEADER = struct.Struct("<8sIIQBB6s32s")       # 64 bytes: magic, version, n_sections, file_bytes, part, extra_parts, -, pack_id
ENTRY = struct.Struct("<64sQQ32sB15s")        # 128 bytes: name, offset, bytes, sha256, part, -
PART = struct.Struct("<Q32s")                 # 40 bytes, part 1 only, after the section table: a later part's size and pack_id
MAX_SECTIONS = (HEADER_BYTES - HEADER.size) // ENTRY.size
MAX_PARTS = 99                                 # two digits in the file names
FIRST_SUFFIX = "-01.basalt"
COPY_CHUNK = 64 << 20


def _align(n: int) -> int:
    return (n + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN


class Stream:
    """A part of `add_parts` produced on the fly: `size` bytes yielded by the iterable `chunks`."""

    def __init__(self, size: int, chunks):
        self.size, self.chunks = size, chunks


def part_path(first: str, index: int) -> str:
    """The file of part `index` (from 0) of the pack whose first part is `first`: its trailing -01 becomes -02, -03, ..."""
    if not first.endswith(FIRST_SUFFIX):
        raise ValueError(f"{os.path.basename(first)}: not named -01")
    return f"{first[:-len(FIRST_SUFFIX)]}-{index + 1:02d}.basalt"


def pack_id_of(table: list[tuple[str, int, int, int, bytes]]) -> bytes:
    """The identity of a pack across its parts: the SHA-256 of its section table (name, part, offset, bytes, sha256)."""
    h = hashlib.sha256()
    for name, part, off, size, digest in table:
        h.update(name.encode() + b"\0" + struct.pack("<BQQ", part, off, size) + digest)
    return h.digest()


def build_header(part: int, extra_parts: int, pack_id: bytes, file_bytes: int,
                 table: list[tuple[str, int, int, int, bytes]], later: list[int] = (), version: int | None = None) -> bytes:
    """The 64 KiB header of one file: `table` is (name, part, offset, bytes, sha256) of the sections it lists (every one
    in part 1, its own in a later part); `later` the sizes of parts 2.. (part 1 only). A pack of one file is version 2,
    byte for byte as before parts existed, so older engines read it; a pack in parts is version 3 in every file."""
    if len(table) > MAX_SECTIONS or HEADER.size + len(table) * ENTRY.size + len(later) * PART.size > HEADER_BYTES:
        raise ValueError("too many sections")
    head = HEADER.pack(MAGIC, (VERSION if extra_parts else LEGACY_VERSION) if version is None else version, len(table), file_bytes, part, extra_parts, b"\0" * 6, pack_id)
    head += b"".join(ENTRY.pack(n.encode(), o, b, d, pt, b"\0" * 15) for n, pt, o, b, d in table)
    head += b"".join(PART.pack(n, pack_id) for n in later)
    return head + b"\0" * (HEADER_BYTES - len(head))


class ModelWriter:
    """Sections are appended in order; the header and table are written by close().
    `section_limit` (bytes, class attribute) refuses a section larger than one part may hold, naming it."""

    section_limit: int | None = None

    def __init__(self, path: str, *, exclusive: bool = False):
        self.path = path
        self.f = open(path, "xb" if exclusive else "wb")
        try:
            self.f.write(b"\0" * HEADER_BYTES)
        except BaseException:
            self.f.close()
            raise
        self.entries: list[tuple[str, int, int, bytes]] = []

    def _start(self, name: str) -> int:
        if len(name.encode()) >= 64:
            raise ValueError(f"section name too long: {name}")
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        if len(self.entries) >= MAX_SECTIONS:
            raise ValueError("too many sections")
        off = _align(self.f.tell())
        self.f.write(b"\0" * (off - self.f.tell()))
        return off

    def add_bytes(self, name: str, data: bytes) -> None:
        off = self._start(name)
        self.f.write(data)
        self._check(name, len(data))
        self.entries.append((name, off, len(data), hashlib.sha256(data).digest()))

    def _check(self, name: str, size: int) -> None:
        if self.section_limit is not None and _align(HEADER_BYTES) + size > self.section_limit:
            raise ValueError(f"section {name}: {size} bytes, more than a part may hold")

    def add_file(self, name: str, src: str, offset: int = 0, size: int | None = None) -> None:
        """Copy `size` bytes of `src` from `offset` (the whole rest of the file by default)."""
        off = self._start(name)
        h = hashlib.sha256()
        left = (os.path.getsize(src) - offset) if size is None else size
        self._check(name, left)
        n = 0
        with open(src, "rb") as s:
            s.seek(offset)
            while left > 0:
                b = s.read(min(COPY_CHUNK, left))
                if not b:
                    raise IOError(f"{src}: short read")
                h.update(b)
                self.f.write(b)
                left -= len(b)
                n += len(b)
        self.entries.append((name, off, n, h.digest()))

    def add_chunks(self, name: str, chunks) -> int:
        """One section from an iterator of byte chunks (streamed, hashed as written).  Returns its size."""
        off = self._start(name)
        h = hashlib.sha256()
        n = 0
        for b in chunks:
            h.update(b)
            self.f.write(b)
            n += len(b)
        self._check(name, n)
        self.entries.append((name, off, n, h.digest()))
        return n

    def add_parts(self, name: str, parts, align: int = TENSOR_ALIGN) -> list[int]:
        """One section of several parts, each at a multiple of `align` (zero padded). A part is bytes, a Stream or
        (src_path, offset, size); returns each part's offset. The hash covers the whole section."""
        off = self._start(name)
        h = hashlib.sha256()
        pos, offsets = 0, []

        def put(b: bytes) -> None:
            nonlocal pos
            h.update(b)
            self.f.write(b)
            pos += len(b)

        for part in parts:
            pad = (-pos) % align
            if pad:
                put(b"\0" * pad)
            offsets.append(pos)
            if isinstance(part, (bytes, bytearray)):
                put(bytes(part))
                continue
            if isinstance(part, Stream):
                n0 = pos
                for b in part.chunks:
                    put(b)
                if pos - n0 != part.size:
                    raise IOError(f"stream part: {pos - n0} bytes, expected {part.size}")
                continue
            src, o, size = part
            left = size
            with open(src, "rb") as s:
                s.seek(o)
                while left > 0:
                    b = s.read(min(COPY_CHUNK, left))
                    if not b:
                        raise IOError(f"{src}: short read")
                    put(b)
                    left -= len(b)
        self._check(name, pos)
        self.entries.append((name, off, pos, h.digest()))
        return offsets

    def close(self) -> None:
        end = self.f.tell()
        self.f.seek(0)
        self.f.write(build_header(0, 0, b"\0" * 32, end, [(n, 0, o, b, d) for n, o, b, d in self.entries]))
        self.f.close()


def _sync(f) -> None:
    f.flush()
    os.fsync(f.fileno())


def _write_zeros(f, n: int) -> None:
    while n > 0:
        k = min(COPY_CHUNK, n)
        f.write(b"\0" * k)
        n -= k


@contextmanager
def _pack_writer(path: str):
    """Hold exclusive access to this file among pack writers until the operation finishes."""
    with open(path, "r+b") as f:
        fd = f.fileno()
        try:
            if os.name == "nt":
                import msvcrt

                # Windows locks are mandatory. Keep the lock beyond the data readers access.
                lock_offset = 1 << 62
                f.seek(lock_offset)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN):
                raise OSError(error.errno, f"cannot lock pack for writing: {error.strerror}", path) from error
            raise BlockingIOError(errno.EAGAIN, "pack is being modified by another writer", path) from error

        try:
            f.seek(0)
            yield f
        finally:
            if os.name == "nt":
                f.seek(lock_offset)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _pack_stat(path: str, f) -> os.stat_result:
    info = os.fstat(f.fileno())
    if not os.path.samestat(info, os.stat(path)):
        raise ValueError(f"{path}: pack file changed during update")
    return info


_APPENDED_HEADER = "appended-header.bin"


def append_section(path: str, name: str, src: str, new_meta: bytes, undo_dir: str, *,
                   expected_source: tuple[int, bytes] | None = None, expected_meta: bytes | None = None) -> ModelFile:
    """Adds a section to a file without moving or changing any other: the section and `new_meta` go past the file's end,
    then one write replaces the header and table, then the old meta's bytes, now a gap, are zeroed. Until that one write the
    file reads as it did. `undo_dir` (new) keeps what undo_append restores. A caller deriving metadata from the
    inputs can bind the append to the source (size, SHA-256) and the old metadata SHA-256.
    Returns the verified header snapshot for reporting names and size."""
    with _pack_writer(path) as f:
        if os.path.exists(split_journal(path)):
            raise ValueError(f"{path}: resume the in-place split before appending a section")
        info = _pack_stat(path, f)
        head = f.read(HEADER_BYTES)
        m = ModelFile(path, _snapshot=(head, info.st_size))
        if len(m.parts) > 1:
            raise ValueError(f"{path}: a pack of several parts takes no new section; join it first (tools/resplit.py)")
        if name in m.sections or len(name.encode()) >= 64:
            raise ValueError(f"{path}: cannot add a section named {name}")
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
        if os.path.samestat(info, os.stat(src)):
            raise ValueError(f"{path}: cannot append a file to itself")
        _, version, n, file_bytes, *_ = HEADER.unpack_from(head, 0)
        if n + 1 > MAX_SECTIONS:
            raise ValueError(f"{path}: the section table is full")
        if info.st_size != file_bytes:
            raise ValueError(f"{path}: {info.st_size} bytes, its table says {file_bytes}")
        old_off, old_size = m.section("meta")
        if old_off < HEADER_BYTES or old_off + old_size > file_bytes:
            raise ValueError(f"{path}: invalid meta section range")
        f.seek(old_off)
        old_meta = f.read(old_size)
        digest = hashlib.sha256(old_meta).digest()
        if digest != m.sections["meta"][2]:
            raise ValueError(f"{path}: its meta section does not match its hash")
        if expected_meta is not None and digest != expected_meta:
            raise ValueError(f"{path}: pack metadata changed before append")
        os.makedirs(undo_dir)
        with open(os.path.join(undo_dir, "header.bin"), "wb") as u:
            u.write(head)
            _sync(u)
        with open(os.path.join(undo_dir, "meta.bin"), "wb") as u:
            u.write(old_meta)
            _sync(u)
        _sync_dir(undo_dir)
        _sync_dir(os.path.dirname(os.path.abspath(undo_dir)))

        _pack_stat(path, f)
        appended_header = os.path.join(undo_dir, _APPENDED_HEADER)
        receipt_written = False
        header_touched = False
        clearing_meta = False
        try:
            off = _align(file_bytes)
            f.seek(file_bytes)
            _write_zeros(f, off - file_bytes)
            h = hashlib.sha256()
            size = 0
            with open(src, "rb") as s:
                while b := s.read(COPY_CHUNK):
                    if expected_source is not None and size + len(b) > expected_source[0]:
                        raise ValueError(f"{src}: source changed during append")
                    h.update(b)
                    f.write(b)
                    size += len(b)
            digest = h.digest()
            if expected_source is not None and (size, digest) != expected_source:
                raise ValueError(f"{src}: source changed during append")
            meta_off = _align(off + size)
            _write_zeros(f, meta_off - (off + size))
            f.write(new_meta)
            end = meta_off + len(new_meta)
            _sync(f)

            table = [(k, 0, v[0], v[1], v[2]) for k, v in m.sections.items() if k != "meta"]
            meta_digest = hashlib.sha256(new_meta).digest()
            table += [(name, 0, off, size, digest),
                      ("meta", 0, meta_off, len(new_meta), meta_digest)]
            new_head = build_header(0, 0, b"\0" * 32, end, table, version=version)
            _pack_stat(path, f)
            f.seek(0)
            if f.read(HEADER_BYTES) != head:
                raise ValueError(f"{path}: pack changed during append")
            with open(appended_header, "xb") as u:
                receipt_written = True
                u.write(new_head)
                u.write(hashlib.sha256(head).digest())
                _sync(u)
            _sync_dir(undo_dir)
            header_touched = True
            f.seek(0)
            f.write(new_head)
            _sync(f)
            clearing_meta = True
            f.seek(old_off)
            _write_zeros(f, old_size)
            _sync(f)
            actual_size = _pack_stat(path, f).st_size
            f.seek(0)
            actual_head = f.read(HEADER_BYTES)
            if actual_size != end or actual_head != new_head:
                raise ValueError(f"{path}: the new header does not read back as written")
            if not _verify_range(f, off, size, digest) or not _verify_range(f, meta_off, len(new_meta), meta_digest):
                raise ValueError(f"{path}: the new sections do not read back as written")
            _pack_stat(path, f)
            return ModelFile(path, one_file=True, _snapshot=(actual_head, actual_size))
        except BaseException as error:
            try:
                # Retire the exact-header receipt before restoring the pack to an appendable size.
                # Until the original header is durable, keep the receipt for interrupted recovery.
                if clearing_meta:
                    f.seek(old_off)
                    f.write(old_meta)
                    _sync(f)
                if header_touched:
                    f.seek(0)
                    f.write(head)
                    _sync(f)
                if receipt_written:
                    os.unlink(appended_header)
                    _sync_dir(undo_dir)
                f.truncate(file_bytes)
                _sync(f)
            except OSError as restore:
                raise OSError(f"{error}. Could not restore {path}: {restore}. Undo data in {undo_dir}") from error
            raise


def undo_append(path: str, undo_dir: str) -> int:
    """Restores the file append_section changed, bit for bit, and returns its restored size."""
    with _pack_writer(path) as f:
        if os.path.exists(split_journal(path)):
            raise ValueError(f"{path}: resume the in-place split before rolling back an append")
        info = _pack_stat(path, f)
        with open(os.path.join(undo_dir, "header.bin"), "rb") as u:
            head = u.read()
        with open(os.path.join(undo_dir, "meta.bin"), "rb") as u:
            old_meta = u.read()
        if len(head) != HEADER_BYTES:
            raise ValueError(f"{undo_dir}: not what append_section kept")
        magic, version, n, file_bytes, part, extra, *_rest = HEADER.unpack_from(head, 0)
        if (magic != MAGIC or version not in (LEGACY_VERSION, VERSION) or n > MAX_SECTIONS
                or part or extra or file_bytes < HEADER_BYTES):
            raise ValueError(f"{undo_dir}: not what append_section kept")
        old = ModelFile(path, one_file=True, _snapshot=(head, file_bytes))
        if len(old.sections) != n or "meta" not in old.sections:
            raise ValueError(f"{undo_dir}: not what append_section kept")
        old_off, old_size, old_digest = old.sections["meta"]
        if (old_off < HEADER_BYTES or old_off + old_size > file_bytes or len(old_meta) != old_size
                or hashlib.sha256(old_meta).digest() != old_digest):
            raise ValueError(f"{undo_dir}: meta.bin does not match header.bin")
        appended_header = os.path.join(undo_dir, _APPENDED_HEADER)
        original_digest = hashlib.sha256(head).digest()
        try:
            with open(appended_header, "rb") as u:
                receipt = u.read(HEADER_BYTES + len(original_digest) + 1)
        except FileNotFoundError:
            receipt = None
        current = f.read(HEADER_BYTES)
        if current != head:
            if receipt is None:
                raise ValueError(f"{path}: does not match {undo_dir}: no committed append header. "
                                 "Use the undo directory from the current append or restore a pack backup.")
            if (len(current) != HEADER_BYTES or receipt != current + original_digest
                    or info.st_size != HEADER.unpack_from(current, 0)[3] or info.st_size <= file_bytes):
                raise ValueError(f"{path}: does not match {undo_dir}")
        if info.st_size < file_bytes:
            raise ValueError(f"{path}: shorter than {undo_dir}'s recorded size ({file_bytes})")
        _pack_stat(path, f)
        if not _verify_range(f, old_off, old_size, old_digest):
            f.seek(old_off)
            f.write(old_meta)
            _sync(f)
        if current != head:
            f.seek(0)
            f.write(head)
        if receipt is not None:
            _sync(f)
            os.unlink(appended_header)
            _sync_dir(undo_dir)
        if info.st_size != file_bytes:
            f.truncate(file_bytes)
            _sync(f)
        return file_bytes


def _verify_range(f, off: int, size: int, digest: bytes, chunk_bytes: int = COPY_CHUNK) -> bool:
    h = hashlib.sha256()
    f.seek(off)
    left = size
    while left > 0:
        b = f.read(min(chunk_bytes, left))
        if not b:
            return False
        h.update(b)
        left -= len(b)
    return h.digest() == digest


def _read_head(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read(HEADER_BYTES)


class ModelFile:
    """A pack: `path` is its file, or its part 1 (NAME-01.basalt) when it comes in parts. `sections` maps each name to
    (offset inside its part's file, bytes, sha256); `parts` lists the files, `part_of` the index of each section's."""

    def __init__(self, path: str, versions: tuple[int, ...] = (LEGACY_VERSION, VERSION), one_file: bool = False, *,
                 _snapshot: tuple[bytes, int] | None = None):
        """`one_file` refuses packs of parts. Writers pass `_snapshot` from the locked file handle."""
        self.path = path
        label = os.path.basename(path)
        head = _read_head(path) if _snapshot is None else _snapshot[0]
        magic, version, n, file_bytes, part, extra, _, pack_id = HEADER.unpack_from(head, 0)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a .basalt model file")
        if version not in versions:
            hint = f"; upgrade it with {MIGRATION}" if version < LEGACY_VERSION else ""
            raise ValueError(f"{path}: .basalt version {version}, this build reads versions {LEGACY_VERSION} and {VERSION}{hint}")
        if part != 0:
            raise ValueError(f"{label}: not part 1")
        if version == LEGACY_VERSION and extra:
            raise ValueError(f"{path}: version {version} has no parts")
        self.version = version
        if one_file and extra:
            raise ValueError(f"{label}: this tool reads one file, not parts; join it first (tools/resplit.py)")
        size_on_disk = os.path.getsize(path) if _snapshot is None else _snapshot[1]
        if size_on_disk < file_bytes:
            raise ValueError(f"{path}: truncated ({size_on_disk} of {file_bytes} bytes)")
        self.parts = [path]
        self.part_bytes = [file_bytes]
        for i in range(1, extra + 1):
            size, pid = PART.unpack_from(head, HEADER.size + n * ENTRY.size + (i - 1) * PART.size)
            where = part_path(path, i)
            name = os.path.basename(where)
            if not os.path.exists(where):
                raise ValueError(f"{name}: missing")
            if os.path.getsize(where) < HEADER_BYTES:
                raise ValueError(f"{name}: not this pack")
            h = HEADER.unpack_from(_read_head(where), 0)
            if h[0] != MAGIC or h[1] != VERSION or h[4] != i or h[5] != extra or h[7] != pack_id or pid != pack_id \
                    or h[3] != size:
                raise ValueError(f"{name}: not this pack")
            if os.path.getsize(where) < size:
                raise ValueError(f"{name}: truncated")
            self.parts.append(where)
            self.part_bytes.append(size)
        self.pack_id = pack_id
        self.sections: dict[str, tuple[int, int, bytes]] = {}
        self.part_of: dict[str, int] = {}
        for i in range(n):
            name, off, size, digest, pt, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
            name = name.rstrip(b"\0").decode()
            if pt > extra:
                raise ValueError(f"{path}: section {name} names a part the pack does not have")
            self.sections[name] = (off, size, digest)
            self.part_of[name] = pt

    @property
    def total_bytes(self) -> int:
        """The size of every part together."""
        return sum(self.part_bytes)

    def names(self) -> list[str]:
        return list(self.sections)

    def section(self, name: str) -> tuple[int, int]:
        off, size, _ = self.sections[name]
        return off, size

    def at(self, name: str) -> tuple[str, int, int]:
        """(the part file that holds the section, its offset in that file, its bytes)."""
        off, size, _ = self.sections[name]
        return self.parts[self.part_of[name]], off, size

    def read(self, name: str) -> bytes:
        path, off, size = self.at(name)
        with open(path, "rb") as f:
            f.seek(off)
            return f.read(size)

    def verify(self, name: str, chunk_bytes: int = COPY_CHUNK) -> bool:
        digest = self.sections[name][2]
        path, off, size = self.at(name)
        with open(path, "rb") as f:
            return _verify_range(f, off, size, digest, chunk_bytes)


# ---------------------------------------------------------------------------------------------------------------- parts

def stem_of(path: str) -> str:
    """The pack's name without its part number and extension: DeepSeek-V4.1-Flash-1214-01.basalt -> DeepSeek-V4.1-Flash-1214."""
    name = os.path.basename(path)
    if name.endswith(FIRST_SUFFIX):
        return name[:-len(FIRST_SUFFIX)]
    if name.endswith(".basalt"):
        return name[:-len(".basalt")]
    return name


def glue_names(meta: bytes, names) -> set[str]:
    """The sections that must share a part: `gguf` and every section a tensor of meta.tensors lives in (the engine reads
    them through one GGUF view of one file)."""
    tensors = json.loads(meta).get("tensors") or {}
    group = {"gguf"} | {t["section"] for t in tensors.values() if isinstance(t, dict) and isinstance(t.get("section"), str)}
    group &= set(names)
    return group if len(group) > 1 else set()


def _end_after(pos: int, sizes) -> int:
    for size in sizes:
        pos = _align(pos) + size
    return pos


def plan_parts(sections: list[tuple[str, int]], limit: int, glue=frozenset()) -> list[list[str]]:
    """Packs `sections` ((name, bytes) in file order) greedily into parts of at most `limit` bytes each (a part is its
    header and its sections at 2 MiB multiples). The sections of `glue` count as one. One that cannot fit a part alone
    is an error naming it. Returns the section names of each part."""
    atoms: list[list[tuple[str, int]]] = []
    glued = None
    for name, size in sections:
        if name in glue:
            if glued is not None:
                atoms[glued].append((name, size))
                continue
            glued = len(atoms)
        atoms.append([(name, size)])
    parts: list[list[str]] = []
    cur: list[str] = []
    pos = HEADER_BYTES
    for atom in atoms:
        sizes = [s for _, s in atom]
        label = " + ".join(n for n, _ in atom)
        if _end_after(HEADER_BYTES, sizes) > limit:
            raise ValueError(f"section {label}: {sum(sizes)} bytes, more than a part of {limit} bytes may hold")
        if cur and _end_after(pos, sizes) > limit:
            parts.append(cur)
            cur, pos = [], HEADER_BYTES
        cur += [n for n, _ in atom]
        pos = _end_after(pos, sizes)
    parts.append(cur)
    if len(parts) > MAX_PARTS:
        raise ValueError(f"{len(parts)} parts, at most {MAX_PARTS}: raise the part size")
    return parts


class PartPlan:
    """Where each section goes when a pack with sections `info` ({name: (bytes, sha256)}, in table order) is cut as
    `plan` says: `where[name]` = (part, offset), `sizes` = each part's file size, and the headers."""

    def __init__(self, info: dict[str, tuple[int, bytes]], plan: list[list[str]]):
        self.plan = plan
        self.where: dict[str, tuple[int, int]] = {}
        self.sizes: list[int] = []
        for k, names in enumerate(plan):
            pos = HEADER_BYTES
            for n in names:
                off = _align(pos)
                self.where[n] = (k, off)
                pos = off + info[n][0]
            self.sizes.append(pos)
        self.table = [(n, self.where[n][0], self.where[n][1], info[n][0], info[n][1]) for n in info]
        self.pack_id = pack_id_of(self.table) if len(plan) > 1 else b"\0" * 32

    def header(self, k: int) -> bytes:
        own = [e for e in self.table if e[1] == k]
        own.sort(key=lambda e: e[2])
        if k == 0:
            return build_header(0, len(self.plan) - 1, self.pack_id, self.sizes[0], self.table, self.sizes[1:])
        return build_header(k, len(self.plan) - 1, self.pack_id, self.sizes[k], own)

    def paths(self, folder: str, stem: str) -> list[str]:
        if len(self.plan) == 1:
            return [os.path.join(folder, stem + ".basalt")]
        first = os.path.join(folder, stem + FIRST_SUFFIX)
        return [first] + [part_path(first, k) for k in range(1, len(self.plan))]


def _info_of(m: "ModelFile") -> dict[str, tuple[int, bytes]]:
    return {n: (v[1], v[2]) for n, v in m.sections.items()}


def resplit(src: str, out_dir: str, limit: int) -> list[str]:
    """Writes the pack at `src` (one file or part 1) as a pack of parts of at most `limit` bytes in `out_dir`, a plain
    NAME.basalt when it fits one file. Every section arrives byte for byte and is checked against its hash on the way.
    Nothing existing is overwritten; what a failure wrote is removed. Returns the files."""
    m = ModelFile(src)
    plan = PartPlan(_info_of(m), plan_parts([(n, v[1]) for n, v in m.sections.items()], limit,
                                            glue_names(m.read("meta"), m.sections) if "meta" in m.sections else frozenset()))
    paths = plan.paths(out_dir, stem_of(src))
    for p in paths:
        if os.path.exists(p):
            raise FileExistsError(p)
    made: list[str] = []
    try:
        for k, p in enumerate(paths):
            with open(p, "xb") as f:
                made.append(p)
                f.write(b"\0" * HEADER_BYTES)
                for n in plan.plan[k]:
                    path, off, size = m.at(n)
                    f.seek(plan.where[n][1])
                    h = hashlib.sha256()
                    with open(path, "rb") as s:
                        s.seek(off)
                        left = size
                        while left > 0:
                            b = s.read(min(COPY_CHUNK, left))
                            if not b:
                                raise IOError(f"{path}: short read in {n}")
                            h.update(b)
                            f.write(b)
                            left -= len(b)
                    if h.digest() != m.sections[n][2]:
                        raise ValueError(f"{os.path.basename(src)}: section {n} does not match its hash")
                f.truncate(plan.sizes[k])
                f.seek(0)
                f.write(plan.header(k))
                _sync(f)
    except BaseException:
        for p in made:
            try:
                os.remove(p)
            except OSError:
                pass
        raise
    return paths


def _read_at(f, off: int, n: int) -> bytes:
    """`n` bytes at `off` of the unbuffered binary file `f` (it is used by one thread)."""
    f.seek(off)
    out = bytearray()
    while len(out) < n:
        b = f.read(n - len(out))
        if not b:
            break
        out += b
    return bytes(out)


def _chunk_read_back(path: str, off: int, n: int, buf) -> bytes:
    """`n` bytes at `off` (a multiple of 4096) of `path`, which the caller has already fsynced, read through a fresh
    handle. The guarantee that they come from the disk and not the page cache depends on the platform. Where the OS has
    O_DIRECT (Linux) the read bypasses the cache and `buf` (page-aligned, a multiple of 4096 bytes) receives it.
    Elsewhere (Windows, macOS) Python has no uncached open: the fsync (FlushFileBuffers, F_FULLFSYNC) has made the
    data durable, and the read is served by the OS cache, which holds what the write put there and so catches a
    wrong write but not a disk that returns other bytes than it stored."""
    flag = getattr(os, "O_DIRECT", 0)
    if not flag:
        with open(path, "rb", buffering=0) as f:
            return _read_at(f, off, n)
    fd = os.open(path, os.O_RDONLY | flag)
    with os.fdopen(fd, "rb", buffering=0) as f:
        f.seek(off)
        want = (n + 4095) // 4096 * 4096
        got = f.readinto(memoryview(buf)[:want])
        return bytes(memoryview(buf)[:min(got or 0, n)])


def _sync_dir(folder: str) -> None:
    """Makes a rename in `folder` durable. Windows has no directory handle to fsync; NTFS journals the rename."""
    if os.name == "nt":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def split_journal(path: str) -> str:
    """The journal path used by an in-place split of this pack."""
    return os.path.join(os.path.dirname(os.path.abspath(path)), stem_of(path) + ".split")


def split_in_place(path: str, limit: int, chunk: int = 256 << 20) -> list[str]:
    """Cuts the one-file pack at `path` into parts of at most `limit` bytes without a second copy of it: the sections
    of the later parts move out of the file's tail into their new files, chunk by chunk, and each chunk is read back
    from the disk and compared before the file is shortened past it. The head of the file stays where it is as part 1.
    A crash loses nothing: the journal NAME.split keeps what resumes the work (run it again), and a chunk is in the old
    file or in a verified new one. Returns the files. Sections in part 1 must stay at their original offsets."""
    path = os.fspath(path)
    absolute = os.path.abspath(path)
    folder = os.path.dirname(absolute)
    stem = stem_of(path)
    first = os.path.join(folder, stem + FIRST_SUFFIX)
    journal = split_journal(path)
    renamed = not os.path.exists(path) and os.path.exists(journal) and os.path.exists(first)
    if renamed:
        path = absolute = first
    needs_rename = os.path.normcase(absolute) != os.path.normcase(first)
    with _pack_writer(path) as src:
        original = _pack_stat(path, src)
        paths = _split_locked(path, src, limit, chunk, renamed=renamed)
    if len(paths) == 1:
        return paths

    # Windows requires the data handle to close before rename. The durable multipart
    # header and journal prevent append or undo from modifying either name.
    if needs_rename:
        if not os.path.samestat(original, os.stat(path)):
            raise ValueError(f"{path}: pack file changed during split")
        if os.path.lexists(first):
            raise FileExistsError(first)
        os.rename(path, first)
    _sync_dir(folder)
    try:
        os.remove(journal)
    except FileNotFoundError:
        pass  # Another splitter finished after the rename.
    return paths


def _split_locked(path: str, src, limit: int, chunk: int, *, renamed: bool) -> list[str]:
    journal = split_journal(path)
    current_size = os.fstat(src.fileno()).st_size
    current_head = _read_at(src, 0, HEADER_BYTES)
    magic, version, _, _, part, extra, _, _ = HEADER.unpack_from(current_head, 0)
    if magic != MAGIC or version not in (LEGACY_VERSION, VERSION) or part != 0:
        raise ValueError(f"{path}: not part 1 of a version {VERSION} pack")
    if renamed and extra == 0:
        raise ValueError(f"{path}: expected the first part of the interrupted split")
    resuming = os.path.exists(journal)
    if extra and not resuming:
        raise ValueError(f"{path}: already in parts")
    head = current_head
    if resuming:
        with open(journal) as j:
            state = json.load(j)
        head = bytes.fromhex(state["header"])
        if state["limit"] != limit or (extra == 0 and head != current_head):
            raise ValueError(f"{journal}: belongs to another split of this file")
    _, _, n, file_bytes, _, _, _, _ = HEADER.unpack_from(head, 0)
    entries = []
    for i in range(n):
        raw, off, size, digest, pt, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
        name = raw.rstrip(b"\0").decode()
        if pt != 0:
            raise ValueError(f"{path}: section {name} names a part the pack does not have")
        entries.append((name, off, size, digest))
    info = {name: (size, digest) for name, _, size, digest in entries}
    src_off = {name: off for name, off, _, _ in entries}
    if resuming:
        glue = set(state["glue"])
    else:
        if current_size != file_bytes:
            raise ValueError(f"{path}: {current_size} bytes, its table says {file_bytes}")
        glue = glue_names(_read_at(src, src_off["meta"], info["meta"][0]), info) if "meta" in info else set()
    plan = PartPlan(info, plan_parts([(e[0], e[2]) for e in entries], limit, glue))
    folder = os.path.dirname(os.path.abspath(path))
    paths = plan.paths(folder, stem_of(path))
    if extra:  # The multipart header is durable; check that this journal created it.
        if current_head != plan.header(0) or current_size != plan.sizes[0]:
            raise ValueError(f"{journal}: belongs to another split of this file")
        for k, part_file in enumerate(paths[1:], 1):
            if _read_head(part_file) != plan.header(k) or os.path.getsize(part_file) != plan.sizes[k]:
                raise ValueError(f"{part_file}: not what this split wrote")
        return paths
    if len(plan.plan) == 1:
        if file_bytes > limit:
            raise ValueError(f"{path}: pack is {file_bytes} bytes, above the {limit}-byte limit. Use tools/resplit.py --out")
        return [path]
    head_end = max((src_off[n_] + info[n_][0] for n_ in plan.plan[0]), default=HEADER_BYTES)
    moved = [n_ for names in plan.plan[1:] for n_ in names]
    if any(src_off[n_] < head_end for n_ in moved):
        raise ValueError(f"{path}: part 1's sections are not all before the others in the file; use tools/resplit.py --out")
    for name in plan.plan[0]:
        if plan.where[name][1] != src_off[name]:
            raise ValueError(f"{path}: part 1 would move section {name}. Use tools/resplit.py --out")
    if not resuming:
        needs_rename = os.path.normcase(os.path.abspath(path)) != os.path.normcase(paths[0])
        for p in paths[1:] + ([paths[0]] if needs_rename else []):
            if os.path.lexists(p):
                raise FileExistsError(p)
        with open(journal + ".tmp", "w") as j:
            json.dump({"limit": limit, "header": head.hex(), "glue": sorted(glue)}, j)
            _sync(j)
        os.replace(journal + ".tmp", journal)
    for k in range(1, len(paths)):
        if not os.path.exists(paths[k]):
            with open(paths[k], "xb") as f:
                f.write(plan.header(k))
                _sync(f)
        elif _read_head(paths[k]) != plan.header(k):
            raise ValueError(f"{paths[k]}: not what this split wrote")
    _sync_dir(folder)
    import mmap
    buf = mmap.mmap(-1, chunk + 4096)
    dsts = {}
    try:
        for k in range(1, len(paths)):
            dsts[k] = open(paths[k], "r+b", buffering=0)
        cut = current_size
        for name in sorted(moved, key=lambda x: -src_off[x]):
            size = info[name][0]
            k, dst = plan.where[name]
            end = min(size, max(0, cut - src_off[name]))
            while end > 0:
                a = (end - 1) // chunk * chunk
                data = _read_at(src, src_off[name] + a, end - a)
                if len(data) != end - a:
                    raise IOError(f"{path}: short read in {name}")
                dsts[k].seek(dst + a)
                dsts[k].write(data)
                _sync(dsts[k])
                if _chunk_read_back(paths[k], dst + a, len(data), buf) != data:
                    raise IOError(f"{paths[k]}: {name} was not written as read; {path} is not shortened")
                cut = src_off[name] + a
                src.truncate(cut)
                _sync(src)
                end = a
        for k in range(1, len(paths)):
            dsts[k].truncate(plan.sizes[k])
            _sync(dsts[k])
        src.truncate(plan.sizes[0])
        _sync(src)
        src.seek(0)
        src.write(plan.header(0))
        _sync(src)
    finally:
        buf.close()
        for f in dsts.values():
            f.close()
    return paths


def verify_all(path: str, workers: int = 4) -> list[str]:
    """Reads every section of the pack back against its hash; the names of those that differ."""
    from concurrent.futures import ThreadPoolExecutor
    m = ModelFile(path)
    names = m.names()
    with ThreadPoolExecutor(workers) as ex:
        return [n for n, ok in zip(names, ex.map(m.verify, names)) if not ok]
