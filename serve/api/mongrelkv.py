"""MongrelKV request validation, security policy, and engine wire keys.

Consumes the canonical `mongrelkv` Python package directly (zero duplicated wire
codec logic). Disabled by default (`allowed_dirs == ()` and `allow_inline == False`)
with zero hot-path overhead when a request carries neither `mongrel_kv` nor `cache_salt`.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import stat
import struct
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

# Internal request/sampling keys attached after preflight validation; stripped from JSON input.
REQUEST_KEY = "_mongrel_kv"
CACHE_SALT_KEY = "_cache_salt"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^(?:0x)?[0-9a-f]{1,8}$")
_HANDLE_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f]")
_ZERO32 = b"\x00" * 32
_BF16_CHECK_CHUNK_ELEMS = 512 * 1024  # 1 MiB L2-resident scratch chunk
_MAX_SALT_BYTES = 256
_MAX_INLINE_BYTES_DEFAULT = 32 * 1024 * 1024
_MAX_PAGE_BYTES_DEFAULT = 1024 * 1024 * 1024
_MAX_JSON_SIDE_BYTES = 4 * 1024 * 1024
_MAX_RESIDENT_PAGES = 64
_NON_THINKING_EFFORTS = frozenset({"none", "off", "disabled", "false", "no_think"})
_MULTIMODAL_PART_TYPES = frozenset({
    "image_url", "input_image", "image",
    "video_url", "input_video", "video",
    "audio_url", "input_audio", "audio",
    "document", "file", "input_file", "media",
})
_MULTIMODAL_PART_KEYS = frozenset({
    "image_url", "input_image", "image",
    "video_url", "input_video", "video",
    "audio_url", "input_audio", "audio",
    "document", "file", "input_file", "media",
})
_ALLOWED_MK_KEYS = frozenset({
    "page_path", "page_b64", "page_handle", "manifest_path", "base_fingerprint_path",
    "pos_offset", "tenant_id", "sha256", "crc32", "system_prompt_sha256", "runtime_oscar_rv_folded",
})


def _is_effort_disabled(val: Any) -> bool:
    if val is None or val == "" or val is False:
        return True
    return isinstance(val, str) and val.strip().lower() in _NON_THINKING_EFFORTS


def _has_multimodal_content(items: Any) -> bool:
    """Return True if any OpenAI/Responses/Anthropic message or input item contains image/video/audio media."""
    if not isinstance(items, (list, tuple)):
        return False
    for item in items:
        if not isinstance(item, Mapping):
            continue
        if item.get("type") in _MULTIMODAL_PART_TYPES or any(k in item for k in _MULTIMODAL_PART_KEYS):
            return True
        for field in ("content", "output"):
            val = item.get(field)
            if isinstance(val, Mapping) and (
                val.get("type") in _MULTIMODAL_PART_TYPES or any(k in val for k in _MULTIMODAL_PART_KEYS)
            ):
                return True
            if isinstance(val, list):
                for part in val:
                    if isinstance(part, Mapping) and (
                        part.get("type") in _MULTIMODAL_PART_TYPES or any(k in part for k in _MULTIMODAL_PART_KEYS)
                    ):
                        return True
    return False


@dataclass(frozen=True)
class MongrelKvConfig:
    """Server-wide fail-closed MongrelKV policy."""

    allowed_dirs: tuple[str, ...] = ()
    hmac_key_file: str = ""
    base_fingerprint_path: str = ""
    allow_inline: bool = False
    max_page_bytes: int = _MAX_PAGE_BYTES_DEFAULT
    max_inline_bytes: int = _MAX_INLINE_BYTES_DEFAULT
    runtime_oscar_rv_folded: bool | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.allowed_dirs) or self.allow_inline

    @classmethod
    def from_args(cls, args) -> "MongrelKvConfig":
        raw_dirs = getattr(args, "enable_mongrel_kv_dir", None)
        dirs = tuple(str(d) for d in raw_dirs if d) if isinstance(raw_dirs, (list, tuple, set)) else ()
        raw_hmac = getattr(args, "mongrel_kv_hmac_key_file", "")
        hmac_file = raw_hmac if isinstance(raw_hmac, str) else ""
        raw_bfp = getattr(args, "mongrel_kv_base_fingerprint", "")
        base_fp = raw_bfp if isinstance(raw_bfp, str) else ""
        raw_inline = getattr(args, "mongrel_kv_allow_inline", False)
        allow_inline = raw_inline if isinstance(raw_inline, bool) else False
        return cls(
            allowed_dirs=dirs,
            hmac_key_file=hmac_file,
            base_fingerprint_path=base_fp,
            allow_inline=allow_inline,
        )

    def engine_flags(self) -> list[str]:
        flags: list[str] = []
        for d in self.allowed_dirs:
            flags += ["--enable-mongrel-kv-dir", d]
        if self.hmac_key_file:
            flags += ["--mongrel-kv-hmac-key-file", self.hmac_key_file]
        if self.base_fingerprint_path:
            flags += ["--mongrel-kv-base-fingerprint", self.base_fingerprint_path]
        if self.allow_inline:
            flags.append("--mongrel-kv-allow-inline")
        return flags


def escape_standard_cache_salt(salt: str) -> str:
    """Prevent caller-supplied standard salts from forging the `mongrelkv:` namespace (spec/SECURITY.md §5)."""
    if salt.startswith("mongrelkv:"):
        return "standard:" + salt
    return salt


def compute_cache_salt(
    page_sha256s: Sequence[str],
    *,
    tenant_id: str = "",
    pos_offset: int = 0,
    system_prompt_sha256: str = "",
    base_fingerprint: str = "",
) -> str:
    """Compute normative spec/SECURITY.md §5 prefix-cache isolation salt (`mongrelkv:<64-hex>`)."""
    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", int(pos_offset) & 0xFFFFFFFF))
    h.update(b"\x00")
    h.update(system_prompt_sha256.encode("utf-8"))
    h.update(b"\x00")
    h.update(base_fingerprint.encode("utf-8"))
    for digest in page_sha256s:
        h.update(b"\x00")
        h.update(digest.encode("utf-8"))
    return "mongrelkv:" + h.hexdigest()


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
    without eagerly unpacking layer tensors to FP32 numpy arrays.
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
    is_generic_global = scope_id == 8
    if is_generic_global:
        if strict_bolt_geometry:
            raise mk_sec.MongrelKVValidationError(
                "MKKV scope_id 8 ('generic_global') is incompatible with strict_bolt_geometry=True"
            )
        scope = "generic_global"
        if n_layers < 1 or n_layers > 64:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV generic_global n_layers ({n_layers}) must be in 1..=64"
            )
        exp_layers = None
    else:
        if scope_id not in mk_mkkv.WIRE_ID_TO_SCOPE:
            raise mk_sec.MongrelKVValidationError(f"Unknown MKKV scope_id {scope_id}")
        scope = mk_mkkv.WIRE_ID_TO_SCOPE[scope_id]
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
            if is_generic_global:
                if is_glob_b != 1:
                    raise mk_sec.MongrelKVValidationError(
                        f"MKKV v1 generic_global layer {lid} requires is_global=1, got {is_glob_b}"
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
            exp_glob = True if is_generic_global else mk_mkkv.is_global_layer(exp_layers[idx])
        pos += desc_size

        if is_generic_global:
            if lid <= prev_lid:
                raise mk_sec.MongrelKVValidationError(
                    f"MKKV generic_global layer[{idx}] id ({lid}) must be strictly ascending after {prev_lid}"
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
        exp_data_len, exp_scales_len = mk_mkkv._expected_mkkv_layer_lengths(
            lq, n_tokens, n_kv_heads, hd
        )
        if k_len != exp_data_len or v_len != exp_data_len:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(data):
            raise mk_sec.MongrelKVValidationError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        layer_decoded = n_tokens * n_kv_heads * hd * 2 * 4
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
        _validate_mkkv_wire_tensor(data, mv, k_start, k_len, ks_start, ks_len, lq, mk_mkkv, mk_sec, np)
        _validate_mkkv_wire_tensor(data, mv, v_start, v_len, vs_start, vs_len, lq, mk_mkkv, mk_sec, np)
        validated_layers.append(
            mk_mkkv.MongrelKVLayer(
                layer_id=lid,
                head_dim=hd,
                is_global=exp_glob,
                quant=lq,
                k=empty_f32,
                v=empty_f32,
            )
        )
    layers = validated_layers
    return mk_mkkv.MongrelKVPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers),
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


def _load_hmac_key(config: MongrelKvConfig) -> bytes | None:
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


def _check_safe_string(val: Any, name: str, *, max_len: int = _MAX_SALT_BYTES) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{name}: expected a string")
    if len(val) > max_len:
        raise ValueError(f"{name}: exceeds {max_len} bytes")
    if not val.isascii() and len(val.encode("utf-8")) > max_len:
        raise ValueError(f"{name}: exceeds {max_len} bytes")
    if _CTRL_CHAR_RE.search(val) is not None:
        raise ValueError(f"{name}: must not contain ASCII control characters")
    return val


def tenant_from_headers(headers: Any) -> str:
    """Extract an unambiguous X-Tenant-Id header value, rejecting conflicting duplicate headers."""
    if headers is None:
        return ""
    get_all = getattr(headers, "get_all", None)
    raw = get_all("X-Tenant-Id") if get_all is not None else [headers.get("X-Tenant-Id")]
    vals = [v for v in (raw or ()) if v is not None]
    if not vals:
        return ""
    cleaned = [_check_safe_string(v, "X-Tenant-Id") for v in vals]
    non_empty = [v for v in cleaned if v != ""]
    if not non_empty:
        return ""
    if len(set(non_empty)) > 1 or (len(cleaned) > 1 and "" in cleaned):
        raise ValueError("mongrel_kv: conflicting duplicate X-Tenant-Id headers")
    return non_empty[0]


def _resolve_in_allowlist(rel_path: str, allowed_dirs: Sequence[str], mk_sec) -> tuple[str, Path]:
    """Resolve `rel_path` across allowlisted directories without swallowing security errors."""
    last_not_found: Exception | None = None
    for d in allowed_dirs:
        try:
            resolved = mk_sec.resolve_mongrelkv_page_path(rel_path, d)
            return d, resolved
        except mk_sec.MongrelKVSecurityError as exc:
            msg = str(exc)
            if "not found" in msg.lower():
                last_not_found = exc
                continue
            raise ValueError(f"mongrel_kv: {exc}") from None
        except mk_sec.MongrelKVError as exc:
            raise ValueError(f"mongrel_kv: {exc}") from None
    raise ValueError(f"mongrel_kv: {last_not_found or 'page path not found in allowlisted directories'}")


def capabilities_for(svc) -> dict[str, Any]:
    """Truthful dynamic MongrelKV capability metadata for GET /props (zero hardcoded Bolt assumptions)."""
    cfg: MongrelKvConfig | None = getattr(svc, "mongrel_kv", None)
    enabled = bool(cfg and cfg.enabled)
    dialect_name = str(getattr(getattr(svc, "dialect", None), "name", "") or "").lower()
    if not enabled:
        fmt, fmts, hybrid = "", [], False
    elif dialect_name == "gemma4":
        fmt, fmts, hybrid = "mkkv", ["mkkv"], False
    elif dialect_name == "qwen4":
        fmt, fmts, hybrid = "mhsp", ["mhsp"], True
    else:
        fmt, fmts, hybrid = "", [], False
    return {
        "supports_mongrel_kv": bool(fmt),
        "supports_mongrel_kv_hybrid": hybrid,
        "mongrel_kv_format": fmt,
        "mongrel_kv_supported_formats": fmts,
        "mongrel_kv_page_cache": bool(cfg and cfg.allow_inline and fmt),
    }


@dataclass(frozen=True)
class ResidentPage:
    handle: str
    tenant_id: str
    page_format: str
    sha256: str
    crc32: int
    raw_bytes: bytes
    n_tokens: int
    has_local_layers: bool = False
    model_fingerprint_hex: str = ""


class MongrelKvPageStore:
    """Bounded, tenant-isolated in-memory resident page cache for /v1/mongrelkv/pages."""

    def __init__(self, max_bytes: int = _MAX_PAGE_BYTES_DEFAULT, max_pages: int = _MAX_RESIDENT_PAGES):
        self._lock = threading.Lock()
        self._max_bytes = max_bytes
        self._max_pages = max_pages
        self._total_bytes = 0
        self._pages: dict[tuple[str, str], ResidentPage] = {}
        self._b64_cache: dict[tuple[str, str], str] = {}

    def register(
        self,
        raw_blob: bytes,
        *,
        tenant_id: str,
        config: MongrelKvConfig | None,
        handle: str | None = None,
        dialect_name: str = "",
    ) -> ResidentPage:
        if config is None or not config.allow_inline:
            raise ValueError("mongrel_kv: /v1/mongrelkv/pages requires --mongrel-kv-allow-inline")
        tenant = _check_safe_string(tenant_id, "tenant_id")
        if not raw_blob or len(raw_blob) > config.max_inline_bytes or len(raw_blob) > self._max_bytes:
            raise ValueError("mongrel_kv: page payload exceeds maximum allowed inline bytes")
        _, mk_sec, mk_mkkv, np, MongrelKVPage, Qwen4StatePage, CascadeStatePage = _import_mongrelkv()
        try:
            page_obj = _parse_mongrelkv_page_fast(raw_blob, mk_sec, mk_mkkv, np)
            sha256_hex, crc32_val = mk_sec.verify_page_security(raw_blob, page_obj)
        except mk_sec.MongrelKVError as exc:
            raise ValueError(f"mongrel_kv: {exc}") from None
        if isinstance(page_obj, CascadeStatePage):
            raise ValueError("mongrel_kv: CHSP hybrid pages are not supported by Basalt (unsupported architecture)")
        has_local = False
        model_fp_hex = ""
        if isinstance(page_obj, MongrelKVPage):
            fmt = "mkkv"
            n_tok = int(page_obj.n_tokens)
            has_local = any(not layer.is_global for layer in page_obj.layers)
            if dialect_name == "qwen4":
                raise ValueError("mongrel_kv: MKKV pages are unsupported on loaded qwen4 model")
        elif isinstance(page_obj, Qwen4StatePage):
            fmt = "mhsp"
            n_tok = int(page_obj.envelope.n_pos)
            model_fp_hex = page_obj.envelope.model_fingerprint.hex()
            if dialect_name == "gemma4":
                raise ValueError("mongrel_kv: MHSP pages are unsupported on loaded gemma4 model")
        else:
            raise ValueError("mongrel_kv: unsupported page type")
        if handle is not None:
            if not isinstance(handle, str) or not _HANDLE_RE.match(handle):
                raise ValueError("mongrel_kv: invalid page handle")
        with self._lock:
            if handle is not None:
                hid = handle
            else:
                hid = f"mkp_{uuid.uuid4().hex[:24]}"
                while (tenant, hid) in self._pages:
                    hid = f"mkp_{uuid.uuid4().hex[:24]}"
            entry = ResidentPage(
                handle=hid, tenant_id=tenant, page_format=fmt,
                sha256=sha256_hex, crc32=crc32_val, raw_bytes=bytes(raw_blob), n_tokens=n_tok,
                has_local_layers=has_local, model_fingerprint_hex=model_fp_hex,
            )
            key = (tenant, hid)
            old = self._pages.get(key)
            delta = len(raw_blob) - (len(old.raw_bytes) if old else 0)
            if old is None and len(self._pages) >= self._max_pages:
                raise ValueError("mongrel_kv: resident page cache full (max page count reached)")
            if self._total_bytes + delta > self._max_bytes:
                raise ValueError("mongrel_kv: resident page cache full (byte budget exceeded)")
            self._pages[key] = entry
            self._b64_cache.pop(key, None)
            self._total_bytes += delta
        return entry

    def get(self, tenant_id: str, handle: str) -> ResidentPage | None:
        with self._lock:
            return self._pages.get((tenant_id, handle))

    def get_b64(self, tenant_id: str, handle: str) -> str | None:
        key = (tenant_id, handle)
        with self._lock:
            cached = self._b64_cache.get(key)
            if cached is not None:
                return cached
            entry = self._pages.get(key)
            if entry is None:
                return None
            raw = entry.raw_bytes
        encoded = base64.b64encode(raw).decode("ascii")
        with self._lock:
            if self._pages.get(key) is entry:
                self._b64_cache[key] = encoded
        return encoded

    def delete(self, tenant_id: str, handle: str) -> bool:
        with self._lock:
            key = (tenant_id, handle)
            old = self._pages.pop(key, None)
            self._b64_cache.pop(key, None)
            if old is None:
                return False
            self._total_bytes -= len(old.raw_bytes)
            return True


def checked(
    req: Mapping[str, Any],
    config: MongrelKvConfig | None,
    *,
    messages: Sequence[Any] | None = None,
    page_store: MongrelKvPageStore | None = None,
    tenant_header: str | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Validate optional `mongrel_kv` and `cache_salt` fields before streaming.

    Returns `(validated_engine_meta_or_None, effective_cache_salt)`.
    Raises `ValueError` (mapped to HTTP 400) on any policy, security, integrity, or wire failure.
    Zero overhead when neither field is present.
    """
    raw_mk = req.get("mongrel_kv")
    top_handle = req.get("mongrel_kv_page_handle")
    top_handle_alias = req.get("mongrelkv_page_handle")
    if top_handle is not None and top_handle_alias is not None and top_handle != top_handle_alias:
        raise ValueError("mongrel_kv: conflicting mongrel_kv_page_handle and mongrelkv_page_handle")
    if top_handle is None:
        top_handle = top_handle_alias
    if raw_mk is not None and top_handle is not None:
        raise ValueError("mongrel_kv: specify either mongrel_kv or mongrel_kv_page_handle, not both")
    if raw_mk is None and top_handle is not None:
        raw_mk = {"page_handle": top_handle}
        if req.get("mongrel_kv_pos_offset") is not None:
            raw_mk["pos_offset"] = req.get("mongrel_kv_pos_offset")
        if req.get("tenant_id") is not None:
            raw_mk["tenant_id"] = req.get("tenant_id")
    raw_salt = req.get("cache_salt")
    if raw_mk is None and raw_salt is None:
        return None, ""

    if raw_mk is None:
        salt = _check_safe_string(raw_salt, "cache_salt")
        return None, escape_standard_cache_salt(salt)

    if not isinstance(raw_mk, Mapping):
        raise ValueError("mongrel_kv: expected a JSON object")
    unknown_keys = set(raw_mk.keys()) - _ALLOWED_MK_KEYS
    if unknown_keys:
        raise ValueError(f"mongrel_kv: unknown field(s): {sorted(unknown_keys)}")
    if config is None or not config.enabled:
        raise ValueError(
            "mongrel_kv: disabled on this server (configure --enable-mongrel-kv-dir or --mongrel-kv-allow-inline)"
        )

    # Enforce enable_thinking == false across OpenAI, Anthropic, Responses, and llama.cpp controls.
    if "enable_thinking" in req and req["enable_thinking"] is not None and req["enable_thinking"] is not False:
        raise ValueError("mongrel_kv: enable_thinking must be false")
    for ekey in ("reasoning_effort", "effort", "effort_name"):
        if ekey in req and not _is_effort_disabled(req[ekey]):
            raise ValueError(f"mongrel_kv: {ekey} must be none/disabled")
    for bkey in (
        "thinking_budget",
        "thinking_budget_tokens",
        "thinking_token_budget",
        "max_thinking_tokens",
        "reasoning_budget",
        "reasoning_budget_tokens",
        "reasoning_max_tokens",
    ):
        if bkey in req and req[bkey] is not None:
            bv = req[bkey]
            if isinstance(bv, bool) or not isinstance(bv, int) or bv != 0:
                raise ValueError(f"mongrel_kv: {bkey} must be 0/disabled")
    out_cfg = req.get("output_config")
    if isinstance(out_cfg, Mapping) and "effort" in out_cfg and not _is_effort_disabled(out_cfg["effort"]):
        raise ValueError("mongrel_kv: output_config.effort must be none/disabled")
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, Mapping):
        for tk in ("enable_thinking", "thinking"):
            if tk in ctk and ctk[tk] is not None and ctk[tk] is not False:
                raise ValueError(f"mongrel_kv: chat_template_kwargs.{tk} must be false")
        for ek in ("reasoning_effort", "effort", "effort_name"):
            if ek in ctk and not _is_effort_disabled(ctk[ek]):
                raise ValueError(f"mongrel_kv: chat_template_kwargs.{ek} must be none/disabled")
        ctk_reas = ctk.get("reasoning")
        if ctk_reas is not None and ctk_reas is not False:
            raise ValueError("mongrel_kv: chat_template_kwargs.reasoning must be disabled")
        for bk in ("thinking_budget", "thinking_budget_tokens", "max_thinking_tokens", "reasoning_budget_tokens"):
            if bk in ctk and ctk[bk] is not None:
                bv = ctk[bk]
                if isinstance(bv, bool) or not isinstance(bv, int) or bv != 0:
                    raise ValueError(f"mongrel_kv: chat_template_kwargs.{bk} must be 0/disabled")
    anth_think = req.get("thinking")
    if isinstance(anth_think, Mapping):
        if not anth_think or anth_think.get("type") != "disabled":
            raise ValueError("mongrel_kv: thinking must be disabled")
        tb = anth_think.get("budget_tokens")
        if tb is not None and (isinstance(tb, bool) or not isinstance(tb, int) or tb != 0):
            raise ValueError("mongrel_kv: thinking.budget_tokens must be 0/disabled")
    elif anth_think is not None and anth_think is not False:
        raise ValueError("mongrel_kv: thinking must be disabled")
    resp_reasoning = req.get("reasoning")
    if isinstance(resp_reasoning, Mapping):
        if not resp_reasoning:
            raise ValueError("mongrel_kv: empty reasoning object is forbidden")
        if "effort" in resp_reasoning and not _is_effort_disabled(resp_reasoning["effort"]):
            raise ValueError("mongrel_kv: reasoning.effort must be none/disabled")
        for rbk in ("budget_tokens", "max_tokens"):
            if rbk in resp_reasoning and resp_reasoning[rbk] is not None:
                raise ValueError(f"mongrel_kv: reasoning.{rbk} must be disabled")
        summary = resp_reasoning.get("summary")
        if summary is not None and summary != "" and (not isinstance(summary, str) or summary.strip().lower() != "none"):
            raise ValueError("mongrel_kv: reasoning.summary must be none/disabled")
    elif resp_reasoning is not None and not _is_effort_disabled(resp_reasoning):
        raise ValueError("mongrel_kv: reasoning must be none/disabled")

    # Pre-stream multimodal + MongrelKV fail-closed guard (guaranteed HTTP 400 across all routes).
    if (_has_multimodal_content(messages) or _has_multimodal_content(req.get("messages"))
            or _has_multimodal_content(req.get("input"))):
        raise ValueError("mongrel_kv: multimodal inputs (images/video/audio) are not supported with MongrelKV")

    page_path = raw_mk.get("page_path")
    page_b64 = raw_mk.get("page_b64")
    page_handle = raw_mk.get("page_handle")
    n_sources = sum(1 for x in (page_path, page_b64, page_handle) if x is not None)
    if n_sources != 1:
        raise ValueError("mongrel_kv: specify exactly one of page_path, page_b64, or page_handle")

    pos_raw = raw_mk.get("pos_offset", 0)
    if isinstance(pos_raw, bool) or not isinstance(pos_raw, int) or pos_raw < 0 or pos_raw > 0xFFFFFFFF:
        raise ValueError("mongrel_kv.pos_offset: expected an integer in [0, 2^32 - 1]")
    pos_offset = int(pos_raw)

    tenant_id = ""
    if raw_mk.get("tenant_id") is not None:
        tenant_id = _check_safe_string(raw_mk["tenant_id"], "mongrel_kv.tenant_id")
    if tenant_header:
        hdr_tenant = _check_safe_string(tenant_header, "X-Tenant-Id")
        if tenant_id and tenant_id != hdr_tenant:
            raise ValueError("mongrel_kv: X-Tenant-Id header conflicts with mongrel_kv.tenant_id")
        tenant_id = hdr_tenant

    resident_entry: ResidentPage | None = None
    if page_handle is not None:
        if not config.allow_inline:
            raise ValueError("mongrel_kv.page_handle: resident page handles require --mongrel-kv-allow-inline")
        if page_store is None:
            raise ValueError("mongrel_kv.page_handle: resident page cache unavailable")
        hid = _check_safe_string(page_handle, "mongrel_kv.page_handle", max_len=128)
        resident_entry = page_store.get(tenant_id, hid)
        if resident_entry is None:
            raise ValueError("mongrel_kv.page_handle: handle not found for this tenant")

    expected_sha256: str | None = None
    if raw_mk.get("sha256") is not None:
        s = _check_safe_string(raw_mk["sha256"], "mongrel_kv.sha256", max_len=64).lower()
        if not _HEX64_RE.match(s):
            raise ValueError("mongrel_kv.sha256: expected 64 lowercase hex characters")
        expected_sha256 = s

    expected_crc32: str | None = None
    if raw_mk.get("crc32") is not None:
        c = raw_mk["crc32"]
        if isinstance(c, bool):
            raise ValueError("mongrel_kv.crc32: expected uint32 or 8-hex string")
        if isinstance(c, int):
            if c < 0 or c > 0xFFFFFFFF:
                raise ValueError("mongrel_kv.crc32: out of uint32 range")
            expected_crc32 = f"{c:08x}"
        elif isinstance(c, str) and _HEX8_RE.match(c.strip().lower()):
            expected_crc32 = f"{int(c.strip().lower(), 16):08x}"
        else:
            raise ValueError("mongrel_kv.crc32: invalid CRC32 format")

    req_sys_sha: str | None = None
    if raw_mk.get("system_prompt_sha256") is not None:
        s = _check_safe_string(raw_mk["system_prompt_sha256"], "mongrel_kv.system_prompt_sha256", max_len=64).lower()
        if not _HEX64_RE.match(s):
            raise ValueError("mongrel_kv.system_prompt_sha256: expected 64 hex characters")
        req_sys_sha = s

    runtime_folded: bool | None = config.runtime_oscar_rv_folded
    if raw_mk.get("runtime_oscar_rv_folded") is not None:
        rf = raw_mk["runtime_oscar_rv_folded"]
        if not isinstance(rf, bool):
            raise ValueError("mongrel_kv.runtime_oscar_rv_folded: must be a strict JSON boolean")
        if config.runtime_oscar_rv_folded is not None and rf is not config.runtime_oscar_rv_folded:
            raise ValueError("mongrel_kv: request runtime_oscar_rv_folded contradicts server runtime policy")
        runtime_folded = rf

    manifest_rel: str | None = None
    if raw_mk.get("manifest_path") is not None:
        manifest_rel = _check_safe_string(raw_mk["manifest_path"], "mongrel_kv.manifest_path", max_len=4096)

    _, mk_sec, mk_mkkv, np, MongrelKVPage, Qwen4StatePage, CascadeStatePage = _import_mongrelkv()
    hmac_key = _load_hmac_key(config)

    expected_base_fp_obj: dict[str, Any] | None = None
    expected_vo_sha: str | None = None
    req_base_fp_obj: dict[str, Any] | None = None
    if config.base_fingerprint_path:
        try:
            expected_base_fp_obj = _load_base_fingerprint(config.base_fingerprint_path, mk_sec)
        except mk_sec.MongrelKVError as exc:
            raise ValueError(f"mongrel_kv: {exc}") from None
    if raw_mk.get("base_fingerprint_path") is not None:
        if not config.allowed_dirs:
            raise ValueError("mongrel_kv.base_fingerprint_path requires --enable-mongrel-kv-dir")
        bfp_rel = _check_safe_string(raw_mk["base_fingerprint_path"], "mongrel_kv.base_fingerprint_path", max_len=4096)
        _, bfp_resolved = _resolve_in_allowlist(bfp_rel, config.allowed_dirs, mk_sec)
        try:
            req_base_fp_obj = _load_base_fingerprint(str(bfp_resolved), mk_sec)
        except mk_sec.MongrelKVError as exc:
            raise ValueError(f"mongrel_kv: {exc}") from None
        if expected_base_fp_obj is None:
            expected_base_fp_obj = req_base_fp_obj
        else:
            if expected_base_fp_obj.get("vo_basis_sha256") != req_base_fp_obj.get("vo_basis_sha256") or (
                expected_base_fp_obj.get("is_oscar_rv_folded") is not req_base_fp_obj.get("is_oscar_rv_folded")
            ):
                raise ValueError("mongrel_kv: request base_fingerprint_path contradicts server base_fingerprint policy")
    if expected_base_fp_obj is not None:
        vo_val = expected_base_fp_obj.get("vo_basis_sha256")
        if isinstance(vo_val, str) and vo_val.strip():
            expected_vo_sha = vo_val.strip().lower()
        if "is_oscar_rv_folded" in expected_base_fp_obj and runtime_folded is not None:
            if expected_base_fp_obj["is_oscar_rv_folded"] is not runtime_folded:
                raise ValueError("mongrel_kv: base_fingerprint is_oscar_rv_folded does not match runtime weights")

    # Derive effective system prompt SHA-256 unconditionally (spec/SECURITY.md §2.1 & §3).
    # For /v1/completions (messages=None), the effective system prompt is empty ("") so prompt-bound
    # pages with a non-empty manifest system_prompt_sha256 always fail closed instead of bypassing checks.
    if messages is not None:
        try:
            eff_sys_prompt = mk_sec.extract_chat_system_prompt(messages)
        except mk_sec.MongrelKVError as exc:
            raise ValueError(f"mongrel_kv: {exc}") from None
    else:
        eff_sys_prompt = ""
    computed_sys_sha = mk_sec.compute_system_prompt_sha256(eff_sys_prompt)
    if req_sys_sha is not None and not hmac.compare_digest(computed_sys_sha, req_sys_sha):
        raise ValueError("mongrel_kv: request system_prompt_sha256 does not match effective system prompt")
    effective_sys_sha: str | None = computed_sys_sha if (messages is not None or req_sys_sha is not None) else None

    manifest_obj: dict[str, Any] | None = None
    page_obj: Any = None
    blob_sha256 = ""
    blob_crc32 = 0
    matched_page_rel = ""
    matched_manifest_rel = ""

    if page_path is not None:
        if not config.allowed_dirs:
            raise ValueError("mongrel_kv.page_path: disk page loading requires --enable-mongrel-kv-dir")
        rel = _check_safe_string(page_path, "mongrel_kv.page_path", max_len=4096)
        matched_dir, _ = _resolve_in_allowlist(rel, config.allowed_dirs, mk_sec)
        if manifest_rel is not None:
            _resolve_in_allowlist(manifest_rel, (matched_dir,), mk_sec)
            matched_manifest_rel = manifest_rel
        try:
            loaded = _load_mongrelkv_page_confined_fast(
                rel,
                allowed_dir=matched_dir,
                manifest_path=manifest_rel,
                expected_crc32=expected_crc32,
                expected_sha256=expected_sha256,
                expected_system_prompt_sha256=req_sys_sha,
                expected_base_fingerprint=expected_vo_sha,
                hmac_key=hmac_key,
                mk_sec=mk_sec,
                mk_mkkv=mk_mkkv,
                np=np,
            )
            mk_sec.verify_effective_system_prompt(
                loaded,
                eff_sys_prompt,
                expected_system_prompt_sha256=req_sys_sha,
            )
        except mk_sec.MongrelKVError as exc:
            raise ValueError(f"mongrel_kv: {exc}") from None
        page_obj = loaded.page
        manifest_obj = loaded.manifest
        blob_sha256 = loaded.sha256
        blob_crc32 = loaded.crc32
        matched_page_rel = rel
        if isinstance(manifest_obj, Mapping):
            if hmac_key is not None and not (manifest_obj.get("content_hash") and manifest_obj.get("checksum")):
                raise ValueError("mongrel_kv: HMAC-authenticated manifest must bind .raw content_hash and combined checksum")
            if isinstance(manifest_obj.get("vo_basis_sha256"), str) and manifest_obj["vo_basis_sha256"].strip():
                nested_bf = manifest_obj.get("base_fingerprint")
                nested_vo = nested_bf.get("vo_basis_sha256") if isinstance(nested_bf, Mapping) else None
                if not isinstance(nested_vo, str) or not hmac.compare_digest(
                    nested_vo.strip().lower(), manifest_obj["vo_basis_sha256"].strip().lower()
                ):
                    raise ValueError("mongrel_kv: unsigned or mismatched top-level vo_basis_sha256 in manifest")
            if isinstance(manifest_obj.get("system_prompt_sha256"), str) and manifest_obj["system_prompt_sha256"].strip():
                effective_sys_sha = computed_sys_sha
    elif resident_entry is not None:
        if not config.allow_inline:
            raise ValueError("mongrel_kv.page_handle: resident page handles require --mongrel-kv-allow-inline")
        if hmac_key is not None or req_sys_sha is not None or expected_base_fp_obj is not None:
            raise ValueError(
                "mongrel_kv.page_handle: inline/resident payloads cannot satisfy manifest/HMAC/provenance policy; use page_path"
            )
        if expected_sha256 is not None and not hmac.compare_digest(resident_entry.sha256, expected_sha256):
            raise ValueError("mongrel_kv: payload SHA-256 mismatch")
        if expected_crc32 is not None and resident_entry.crc32 != int(expected_crc32, 16):
            raise ValueError("mongrel_kv: payload CRC32 mismatch")
        blob_sha256 = resident_entry.sha256
        blob_crc32 = resident_entry.crc32
        page_b64 = page_store.get_b64(tenant_id, resident_entry.handle) if page_store is not None else None
        if page_b64 is None:
            page_b64 = base64.b64encode(resident_entry.raw_bytes).decode("ascii")
    else:
        if not config.allow_inline:
            raise ValueError("mongrel_kv.page_b64: inline base64 payloads require --mongrel-kv-allow-inline")
        if hmac_key is not None or req_sys_sha is not None or expected_base_fp_obj is not None:
            raise ValueError(
                "mongrel_kv.page_b64: inline payloads cannot satisfy manifest/HMAC/provenance policy; use page_path"
            )
        b64_str = _check_safe_string(page_b64, "mongrel_kv.page_b64", max_len=(config.max_inline_bytes * 4) // 3 + 16)
        try:
            raw_blob = base64.b64decode(b64_str.encode("ascii"), validate=True)
        except Exception:
            raise ValueError("mongrel_kv.page_b64: invalid RFC 4648 base64 payload") from None
        if not raw_blob or len(raw_blob) > config.max_inline_bytes:
            raise ValueError(f"mongrel_kv.page_b64: decoded size {len(raw_blob)} outside [1, {config.max_inline_bytes}]")
        try:
            page_obj = _parse_mongrelkv_page_fast(raw_blob, mk_sec, mk_mkkv, np)
            blob_sha256, blob_crc32 = mk_sec.verify_page_security(
                raw_blob,
                page_obj,
                expected_crc32=None,
                expected_sha256=expected_sha256,
            )
            if expected_crc32 is not None and blob_crc32 != int(expected_crc32, 16):
                raise mk_sec.MongrelKVIntegrityError("MongrelKV payload CRC32 mismatch")
        except mk_sec.MongrelKVError as exc:
            raise ValueError(f"mongrel_kv: {exc}") from None

    # Architecture support check: Basalt supports MKKV (Gemma 4) and MHSP (Qwen4); fail closed on CHSP.
    if resident_entry is not None:
        if resident_entry.page_format == "mkkv":
            if resident_entry.has_local_layers and pos_offset > 0:
                raise ValueError(
                    "mongrel_kv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0"
                )
        elif resident_entry.page_format == "mhsp":
            if pos_offset != 0:
                raise ValueError("mongrel_kv: MHSP hybrid pages require pos_offset == 0 and captured_token_origin == 0")
        else:
            raise ValueError("mongrel_kv: unsupported page type")
    else:
        if isinstance(page_obj, CascadeStatePage):
            raise ValueError("mongrel_kv: CHSP hybrid pages are not supported by Basalt (unsupported architecture)")
        captured_origin = 0
        if isinstance(manifest_obj, Mapping) and manifest_obj.get("captured_token_origin") is not None:
            co = manifest_obj["captured_token_origin"]
            if isinstance(co, bool) or not isinstance(co, int) or co < 0 or co > 0xFFFFFFFF:
                raise ValueError("mongrel_kv: manifest captured_token_origin must be an integer in [0, 2^32 - 1]")
            captured_origin = int(co)
        if isinstance(page_obj, MongrelKVPage):
            has_local = any(not layer.is_global for layer in page_obj.layers)
            if has_local and (pos_offset > 0 or captured_origin != 0):
                raise ValueError(
                    "mongrel_kv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0"
                )
        elif isinstance(page_obj, Qwen4StatePage):
            if pos_offset != 0 or captured_origin != 0:
                raise ValueError("mongrel_kv: MHSP hybrid pages require pos_offset == 0 and captured_token_origin == 0")
        else:
            raise ValueError("mongrel_kv: unsupported page type")

    # Enforce strict boolean is_oscar_rv_folded equality across companion, runtime policy, and manifest base_fingerprint.
    if expected_base_fp_obj is not None or runtime_folded is not None:
        if manifest_obj is None:
            raise ValueError("mongrel_kv: base_fingerprint policy requires a verified sidecar manifest")
        nested = manifest_obj.get("base_fingerprint")
        if not isinstance(nested, Mapping) or "is_oscar_rv_folded" not in nested:
            raise ValueError("mongrel_kv: manifest missing base_fingerprint.is_oscar_rv_folded")
        if not isinstance(nested["is_oscar_rv_folded"], bool):
            raise ValueError("mongrel_kv: manifest.base_fingerprint.is_oscar_rv_folded must be a boolean")
        if expected_base_fp_obj is not None and "is_oscar_rv_folded" in expected_base_fp_obj and (
            nested["is_oscar_rv_folded"] is not expected_base_fp_obj["is_oscar_rv_folded"]
        ):
            raise ValueError("mongrel_kv: manifest is_oscar_rv_folded mismatches server base_fingerprint")
        if runtime_folded is not None and nested["is_oscar_rv_folded"] is not runtime_folded:
            raise ValueError("mongrel_kv: manifest is_oscar_rv_folded mismatches runtime weights")

    # Resolve canonical base_fingerprint digest & system_prompt_sha256 for the normative §5 cache salt
    # matching the C++ engine's exact salt transcript (empty string when unbound).
    has_manifest_sys = (
        isinstance(manifest_obj, Mapping)
        and isinstance(manifest_obj.get("system_prompt_sha256"), str)
        and bool(manifest_obj["system_prompt_sha256"].strip())
    )
    salt_sys = (
        effective_sys_sha
        if (effective_sys_sha and (req_sys_sha is not None or has_manifest_sys))
        else ""
    )
    if not salt_sys and has_manifest_sys:
        salt_sys = manifest_obj["system_prompt_sha256"].strip().lower()
    salt_bfp = expected_vo_sha or ""
    if not salt_bfp and isinstance(manifest_obj, Mapping):
        nested = manifest_obj.get("base_fingerprint")
        if isinstance(nested, Mapping) and isinstance(nested.get("vo_basis_sha256"), str):
            salt_bfp = nested["vo_basis_sha256"].strip().lower()
        elif isinstance(manifest_obj.get("model_fingerprint"), str):
            salt_bfp = manifest_obj["model_fingerprint"].strip().lower()
    if not salt_bfp and resident_entry is not None and resident_entry.model_fingerprint_hex:
        salt_bfp = resident_entry.model_fingerprint_hex
    elif not salt_bfp and isinstance(page_obj, Qwen4StatePage):
        salt_bfp = page_obj.envelope.model_fingerprint.hex()

    cache_salt = compute_cache_salt(
        [blob_sha256],
        tenant_id=tenant_id,
        pos_offset=pos_offset,
        system_prompt_sha256=salt_sys,
        base_fingerprint=salt_bfp,
    )

    meta: dict[str, Any] = {
        "pos_offset": pos_offset,
        "sha256": blob_sha256,
        "crc32": f"{blob_crc32:08x}",
        "cache_salt": cache_salt,
    }
    if matched_page_rel:
        meta["page_path"] = matched_page_rel
    else:
        meta["inline_b64"] = str(page_b64)
    if matched_manifest_rel:
        meta["manifest_path"] = matched_manifest_rel
    if effective_sys_sha and (req_sys_sha is not None or has_manifest_sys):
        meta["sys_sha256"] = effective_sys_sha
    if expected_vo_sha:
        meta["base_fp"] = expected_vo_sha
    if runtime_folded is not None:
        meta["folded"] = runtime_folded
    if tenant_id:
        meta["tenant"] = tenant_id
    return meta, cache_salt


def _enc(value: str) -> str:
    return quote(value, safe="/._-:")


def engine_key(meta: Mapping[str, Any] | None, cache_salt: str | None = None) -> str:
    """Serialize validated MongrelKV / cache_salt keys onto the engine's GEN/BGEN/SGEN protocol line."""
    parts: list[str] = []
    if meta:
        if meta.get("page_path"):
            parts.append(f" mk_page={_enc(str(meta['page_path']))}")
        elif meta.get("inline_b64"):
            parts.append(f" mk_inline_b64={meta['inline_b64']}")
        if meta.get("manifest_path"):
            parts.append(f" mk_manifest={_enc(str(meta['manifest_path']))}")
        if meta.get("pos_offset"):
            parts.append(f" mk_pos={int(meta['pos_offset'])}")
        if meta.get("sha256"):
            parts.append(f" mk_sha256={meta['sha256']}")
        if meta.get("crc32"):
            parts.append(f" mk_crc32={meta['crc32']}")
        if meta.get("sys_sha256"):
            parts.append(f" mk_sys_sha256={meta['sys_sha256']}")
        if meta.get("base_fp"):
            parts.append(f" mk_base_fp={_enc(str(meta['base_fp']))}")
        if isinstance(meta.get("folded"), bool):
            parts.append(f" mk_folded={'1' if meta['folded'] else '0'}")
        if meta.get("tenant"):
            parts.append(f" mk_tenant={_enc(str(meta['tenant']))}")
    elif cache_salt:
        parts.append(f" cache_salt={_enc(str(cache_salt))}")
    return "".join(parts)
