"""Fast zero-FP32-decode MKKV v1/v2 validation and strict confined file loaders.

Split out of `serve/api/mongrelkv.py` to keep every source module compact while
preserving zero eager FP32 tensor unpacking and full MongrelKV v1.2.1 parity
(scopes 0..=7, generic_global=8, generic_mla=9, and FWHT layer_quant_id 4..=7).
"""
from __future__ import annotations

import json
import os
import stat
import struct
from pathlib import Path
from typing import Any

_ZERO32 = b"\x00" * 32
_BF16_CHECK_CHUNK_ELEMS = 512 * 1024  # 1 MiB L2-resident scratch chunk
_MAX_JSON_SIDE_BYTES = 4 * 1024 * 1024


def _import_mongrelkv():
    """Import canonical `mongrelkv` package; fail closed if unavailable."""
    try:
        import numpy as np
        import mongrelkv  # type: ignore[import-not-found]
        from mongrelkv import mkkv as mk_mkkv  # type: ignore[import-not-found]
        from mongrelkv import security as mk_sec  # type: ignore[import-not-found]
        from mongrelkv.chsp import CascadeStatePage  # type: ignore[import-not-found]
        from mongrelkv.mhsp import Qwen4StatePage  # type: ignore[import-not-found]
        from mongrelkv.mkkv import MongrelKVPage  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "mongrel_kv: canonical `mongrelkv` Python package is not installed or on PYTHONPATH"
        ) from exc
    return mongrelkv, mk_sec, mk_mkkv, np, MongrelKVPage, Qwen4StatePage, CascadeStatePage


def _validate_mkkv_wire_tensor(
    data: bytes,
    mv: memoryview,
    d_start: int,
    d_len: int,
    s_start: int,
    s_len: int,
    quant,
    mk_mkkv,
    mk_sec,
    np,
) -> None:
    """Validate MKKV wire tensor finiteness & canonicality without allocating FP32 arrays."""
    KvQuantKind = mk_mkkv.KvQuantKind
    if quant == KvQuantKind.BF16:
        step = _BF16_CHECK_CHUNK_ELEMS * 2
        scratch = np.empty(min(d_len // 2, _BF16_CHECK_CHUNK_ELEMS), dtype=np.uint16)
        mask = np.uint16(0x7F80)
        for off in range(d_start, d_start + d_len, step):
            end = min(off + step, d_start + d_len)
            u16 = np.frombuffer(mv[off:end], dtype="<u2")
            buf = scratch[: u16.size]
            np.bitwise_and(u16, mask, out=buf)
            if buf.size > 0 and int(buf.max()) == 0x7F80:
                raise mk_sec.MongrelKVValidationError("MKKV bf16 tensor contains non-finite value")
        return

    scales_u16 = np.frombuffer(mv[s_start : s_start + s_len], dtype="<u2")
    if bool(np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00))):
        raise mk_sec.MongrelKVValidationError("MKKV scales contain non-finite FP16 value")

    if quant == KvQuantKind.INT8_G32:
        if bool(np.any((scales_u16 & np.uint16(0x8000)) != 0)):
            raise mk_sec.MongrelKVValidationError("MKKV int8_g32 contains negative FP16 scale")
        if data.find(b"\x80", d_start, d_start + d_len) != -1:
            raise mk_sec.MongrelKVValidationError(
                "MKKV int8_g32 contains non-canonical quantized value -128"
            )
        zero_groups = np.flatnonzero(scales_u16 == 0)
        if zero_groups.size > 0:
            for g in zero_groups.tolist():
                goff = d_start + g * 32
                if data[goff : goff + 32] != _ZERO32:
                    raise mk_sec.MongrelKVValidationError(
                        "MKKV int8_g32 has zero scale with non-zero quantized element"
                    )
        return

    if quant == KvQuantKind.INT4_G32:
        return

    raise mk_sec.MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")


def _validate_mkkv_no_f32_decode(
    blob: bytes,
    mk_mkkv,
    mk_sec,
    np,
    *,
    strict_bolt_geometry: bool = False,
):
    """Validate an MKKV v1/v2 binary page (headers, descriptors, bounds, finiteness, canonicality)
    without eagerly unpacking layer tensors to FP32 numpy arrays. Supports MongrelKV v1.2.1 scopes
    (0..=7, generic_global=8, generic_mla=9) and FWHT layer_quant_id 4..=7.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise mk_sec.MongrelKVValidationError("MKKV payload must be bytes")
    data = bytes(blob) if not isinstance(blob, bytes) else blob
    resolve_blob = getattr(mk_sec, "resolve_max_blob_bytes", None)
    max_blob = int(resolve_blob()) if callable(resolve_blob) else int(mk_mkkv.MAX_MONGREL_KV_BLOB_BYTES)
    resolve_decoded = getattr(mk_sec, "resolve_max_decoded_bytes", None)
    max_decoded = int(resolve_decoded()) if callable(resolve_decoded) else int(mk_mkkv.MAX_DECODED_BYTES)
    if len(data) > max_blob:
        hard_max = int(getattr(mk_sec, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if len(data) > hard_max
            else f"set MONGRELKV_MAX_BLOB_BYTES to at least {len(data)} to override"
        )
        raise mk_sec.MongrelKVValidationError(
            f"MKKV blob length {len(data)} exceeds {max_blob} bytes ({hint})"
        )
    if len(data) < mk_mkkv.MKKV_HEADER_BYTES:
        raise mk_sec.MongrelKVValidationError(
            f"MKKV blob truncated: {len(data)} < {mk_mkkv.MKKV_HEADER_BYTES}-byte header"
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from(mk_mkkv.MKKV_HEADER_FMT, data, 0)
    if magic != mk_mkkv.MKKV_MAGIC:
        raise mk_sec.MongrelKVValidationError(
            f"MKKV magic mismatch: got {magic!r}, expected {mk_mkkv.MKKV_MAGIC!r}"
        )
    if flags != 0:
        raise mk_sec.MongrelKVValidationError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")

    is_mla = scope_id == 9
    is_generic = scope_id in (8, 9)
    planes = 1 if is_mla else 2
    if is_generic:
        scope = "generic_mla" if is_mla else "generic_global"
        if strict_bolt_geometry:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV scope_id {scope_id} ({scope!r}) is incompatible with strict_bolt_geometry=True"
            )
        max_generic = int(getattr(mk_mkkv, "MKKV_MAX_GENERIC_LAYERS", 64))
        if n_layers < 1 or n_layers > max_generic:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV {scope} n_layers ({n_layers}) must be in 1..={max_generic}"
            )
        exp_layers = None
    else:
        if scope_id not in mk_mkkv.WIRE_ID_TO_SCOPE:
            raise mk_sec.MongrelKVValidationError(f"Unknown MKKV scope_id {scope_id}")
        scope = mk_mkkv.WIRE_ID_TO_SCOPE[scope_id]
        if scope not in mk_mkkv.SCOPE_LAYERS:
            raise mk_sec.MongrelKVValidationError(f"Unsupported MKKV scope {scope!r}")
        exp_layers = mk_mkkv.SCOPE_LAYERS[scope]
        if n_layers != len(exp_layers):
            raise mk_sec.MongrelKVValidationError(
                f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}"
            )
    if n_tokens == 0 or n_kv_heads == 0:
        raise mk_sec.MongrelKVValidationError(
            f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}"
        )
    if strict_bolt_geometry and n_kv_heads != mk_mkkv.BOLT_KV_HEADS:
        raise mk_sec.MongrelKVValidationError(
            f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({mk_mkkv.BOLT_KV_HEADS})"
        )

    KvQuantKind = mk_mkkv.KvQuantKind
    if version == mk_mkkv.MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}"
            )
        desc_size = mk_mkkv.MKKV_V1_LAYER_DESC_BYTES
    elif version == mk_mkkv.MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = KvQuantKind.BF16
        if quant_byte != mk_mkkv.MKKV_QUANT_MIXED_V2:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF"
            )
        if group_size != 0:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV v2 header group_size ({group_size}) must be 0"
            )
        desc_size = mk_mkkv.MKKV_V2_LAYER_DESC_BYTES
    else:
        raise mk_sec.MongrelKVValidationError(
            f"Unsupported MKKV version {version} (expected 1 or 2)"
        )

    expected_kv_fn = getattr(mk_mkkv, "expected_mkkv_layer_kv_lengths", None)
    pos = mk_mkkv.MKKV_HEADER_BYTES
    mv = memoryview(data)
    empty_f32 = np.empty((0,), dtype=np.float32)
    layers = []
    total_decoded_bytes = 0
    prev_lid = -1
    for idx in range(n_layers):
        if pos + desc_size > len(data):
            raise mk_sec.MongrelKVValidationError(f"MKKV truncated layer descriptor at index {idx}")
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                mk_mkkv.MKKV_V1_LAYER_DESC_FMT, data, pos
            )
            if is_glob_b > 1:
                raise mk_sec.MongrelKVValidationError(f"MKKV v1 invalid is_global byte {is_glob_b}")
            if res != 0:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}"
                )
            if is_generic:
                if is_glob_b != 1:
                    raise mk_sec.MongrelKVValidationError(
                        f"MKKV v1 {scope} layer {lid} requires is_global=1, got {is_glob_b}"
                    )
                exp_glob = True
            else:
                exp_lid = exp_layers[idx]
                exp_glob = mk_mkkv.is_global_layer(exp_lid)
                if (is_glob_b == 1) != exp_glob:
                    raise mk_sec.MongrelKVValidationError(
                        f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}"
                    )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                mk_mkkv.MKKV_V2_LAYER_DESC_FMT, data, pos
            )
            lq = KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}"
                )
            if res0 != 0 or res1 != 0:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})"
                )
            exp_glob = True if is_generic else mk_mkkv.is_global_layer(exp_layers[idx])
        pos += desc_size

        if is_generic:
            if lid <= prev_lid:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV {scope} layer[{idx}] id ({lid}) must be strictly ascending after {prev_lid}"
                )
            prev_lid = lid
        else:
            exp_lid = exp_layers[idx]
            if lid != exp_lid:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}"
                )
        if strict_bolt_geometry:
            exp_hd = mk_mkkv.BOLT_GLOBAL_HEAD_DIM if exp_glob else mk_mkkv.BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}"
                )
        if callable(expected_kv_fn):
            exp_k_dlen, exp_v_dlen, exp_k_slen, exp_v_slen = expected_kv_fn(
                scope, lq, n_tokens, n_kv_heads, hd
            )
        else:
            dlen, slen = mk_mkkv._expected_mkkv_layer_lengths(lq, n_tokens, n_kv_heads, hd)
            exp_k_dlen, exp_k_slen = dlen, slen
            exp_v_dlen, exp_v_slen = (0, 0) if is_mla else (dlen, slen)
        if k_len != exp_k_dlen or v_len != exp_v_dlen:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_k_dlen}/{exp_v_dlen}"
            )
        if ks_len != exp_k_slen or vs_len != exp_v_slen:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_k_slen}/{exp_v_slen}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(data):
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        layer_decoded = n_tokens * n_kv_heads * hd * planes * 4
        total_decoded_bytes += layer_decoded
        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len

        layers.append(
            (
                lid,
                hd,
                exp_glob,
                lq,
                k_start,
                k_len,
                v_start,
                v_len,
                ks_start,
                ks_len,
                vs_start,
                vs_len,
            )
        )

    if pos != len(data):
        raise mk_sec.MongrelKVValidationError(
            f"MKKV trailing bytes after payload: {len(data) - pos} unexpected byte(s)"
        )
    if total_decoded_bytes > max_decoded:
        hard_max = int(getattr(mk_sec, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if total_decoded_bytes > hard_max
            else f"set MONGRELKV_MAX_DECODED_BYTES to at least {total_decoded_bytes} to override"
        )
        raise mk_sec.MongrelKVValidationError(
            f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {max_decoded} bytes ({hint})"
        )

    validated_layers = []
    for lid, hd, exp_glob, lq, k_start, k_len, v_start, v_len, ks_start, ks_len, vs_start, vs_len in layers:
        k_sq = getattr(lq, "k_storage_quant", lq)
        _validate_mkkv_wire_tensor(data, mv, k_start, k_len, ks_start, ks_len, k_sq, mk_mkkv, mk_sec, np)
        if not is_mla:
            v_sq = getattr(lq, "v_storage_quant", lq)
            if v_sq is None:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV layer {lid} quant {lq!r} has no V plane for non-MLA scope {scope!r}"
                )
            _validate_mkkv_wire_tensor(data, mv, v_start, v_len, vs_start, vs_len, v_sq, mk_mkkv, mk_sec, np)
        validated_layers.append(
            mk_mkkv.MongrelKVLayer(
                layer_id=lid,
                head_dim=hd,
                is_global=exp_glob,
                quant=lq,
                k=empty_f32,
                v=None if is_mla else empty_f32,
            )
        )
    return mk_mkkv.MongrelKVPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(validated_layers),
    )


def _parse_mongrelkv_page_fast(
    blob: bytes,
    mk_sec,
    mk_mkkv,
    np,
    *,
    strict_bolt_geometry: bool = False,
):
    """Validate/parse any MongrelKV page, avoiding eager FP32 tensor unpacking for MKKV."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise mk_sec.MongrelKVValidationError("MongrelKV payload must be bytes")
    data = bytes(blob) if not isinstance(blob, bytes) else blob
    if len(data) >= 4 and data[:4] == mk_mkkv.MKKV_MAGIC:
        return _validate_mkkv_no_f32_decode(
            data, mk_mkkv, mk_sec, np, strict_bolt_geometry=strict_bolt_geometry
        )
    return mk_sec.parse_mongrelkv_page(data, strict_bolt_geometry=strict_bolt_geometry)


def _load_mongrelkv_page_confined_fast(
    rel_path: str,
    *,
    allowed_dir: str,
    manifest_path: str | None,
    expected_crc32: str | None,
    expected_sha256: str | None,
    expected_system_prompt_sha256: str | None,
    expected_base_fingerprint: str | None,
    hmac_key: bytes | None,
    mk_sec,
    mk_mkkv,
    np,
):
    """Confined descriptor-pinned disk load + security verification without eager MKKV FP32 unpack."""
    manifest_obj: dict[str, Any] | None = None
    raw_sidecar_bytes: bytes | None = None

    parent_fd, leaf, resolved = mk_sec._open_confined_parent_dirfd(allowed_dir, rel_path)
    try:
        resolve_blob = getattr(mk_sec, "resolve_max_blob_bytes", None)
        max_blob = int(resolve_blob()) if callable(resolve_blob) else int(mk_sec.MAX_MONGREL_KV_BLOB_BYTES)
        raw_blob = mk_sec._read_confined_leaf(
            parent_fd, leaf, max_blob, rel_path, optional=False
        )
        assert raw_blob is not None
        stem = Path(leaf).stem
        raw_sidecar_bytes = mk_sec._read_confined_leaf(
            parent_fd,
            f"{stem}.raw",
            max_blob,
            f"{stem}.raw",
            optional=True,
        )
        if manifest_path is None:
            raw_manifest = mk_sec._read_confined_leaf(
                parent_fd,
                f"{stem}.manifest.json",
                mk_sec.MAX_MANIFEST_BYTES,
                f"{stem}.manifest.json",
                optional=True,
            )
            if raw_manifest is None:
                raw_manifest = mk_sec._read_confined_leaf(
                    parent_fd,
                    f"{leaf}.manifest.json",
                    mk_sec.MAX_MANIFEST_BYTES,
                    f"{leaf}.manifest.json",
                    optional=True,
                )
            if raw_manifest is not None:
                manifest_obj = mk_sec.parse_strict_json_object(raw_manifest, f"{stem}.manifest.json")
    finally:
        os.close(parent_fd)

    if manifest_path is not None:
        raw_manifest, _ = mk_sec._read_confined_file(
            allowed_dir, manifest_path, mk_sec.MAX_MANIFEST_BYTES
        )
        manifest_obj = mk_sec.parse_strict_json_object(raw_manifest, manifest_path)

    page = _parse_mongrelkv_page_fast(raw_blob, mk_sec, mk_mkkv, np)
    blob_sha256, blob_crc32 = mk_sec.verify_page_security(
        raw_blob,
        page,
        manifest=manifest_obj,
        raw_sidecar_bytes=raw_sidecar_bytes,
        expected_crc32=None,
        expected_sha256=expected_sha256,
        expected_system_prompt_sha256=expected_system_prompt_sha256,
        expected_base_fingerprint=expected_base_fingerprint,
        hmac_key=hmac_key,
    )
    if expected_crc32 is not None and blob_crc32 != int(expected_crc32, 16):
        raise mk_sec.MongrelKVIntegrityError(
            f"MongrelKV payload CRC32 mismatch: got 0x{blob_crc32:08x}, expected 0x{int(expected_crc32, 16):08x}"
        )
    return mk_sec.LoadedMongrelKVPage(
        page=page,
        sha256=blob_sha256,
        crc32=blob_crc32,
        nbytes=len(raw_blob),
        manifest=manifest_obj,
        source_path=resolved,
    )


def _read_regular_file_strict(path_str: str, max_bytes: int, label: str) -> bytes:
    """Open an operator-configured file with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC and verify S_ISREG."""
    if not path_str or "\x00" in path_str:
        raise ValueError(f"mongrel_kv: invalid {label} path")
    p = Path(path_str)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        raise ValueError(f"mongrel_kv: cannot open {label}: {exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"mongrel_kv: {label} is not a regular file")
        if st.st_size > max_bytes:
            raise ValueError(f"mongrel_kv: {label} exceeds {max_bytes}-byte ceiling")
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"mongrel_kv: {label} exceeded {max_bytes}-byte ceiling")
    return data


def _load_hmac_key(config) -> bytes | None:
    if not config.hmac_key_file:
        return None
    if "\x00" in config.hmac_key_file:
        raise ValueError("mongrel_kv: invalid hmac_key_file path")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(config.hmac_key_file, flags)
    except OSError as exc:
        raise ValueError(f"mongrel_kv: cannot open hmac_key_file: {exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("mongrel_kv: hmac_key_file is not a regular file")
        if hasattr(os, "getuid") and (st.st_mode & 0o077) != 0:
            raise ValueError("mongrel_kv: hmac_key_file must have owner-only permissions (0600)")
        if st.st_size > 65536:
            raise ValueError("mongrel_kv: hmac_key_file exceeds 65536-byte ceiling")
        with os.fdopen(fd, "rb") as f:
            fd = -1
            raw = f.read(65537)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > 65536:
        raise ValueError("mongrel_kv: hmac_key_file exceeded 65536-byte ceiling")
    key = raw.rstrip(b"\r\n")
    if not key:
        raise ValueError("mongrel_kv: HMAC key file must not be empty")
    return key


def _loads_json_no_dups(text: str) -> Any:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out
    return json.loads(text, object_pairs_hook=_hook)


def _load_base_fingerprint(path_str: str, mk_sec) -> dict[str, Any]:
    raw = _read_regular_file_strict(path_str, _MAX_JSON_SIDE_BYTES, "base_fingerprint")
    try:
        obj = _loads_json_no_dups(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"mongrel_kv: malformed base_fingerprint JSON: {exc}") from None
    return mk_sec._validate_base_fingerprint_obj(obj, "base_fingerprint")
