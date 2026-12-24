"""Bounded LRU prefix cache for pre-tokenized post-image prompts and serialized GENI payloads."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading


class CachedTokenIds(list):
    """A list[int] carrying its exact comma-separated GENI payload string.

    Operations that construct a new list (concatenation, slicing, [*ids, *out])
    produce a plain list without `geni_str`, preventing stale serialized payloads.
    """

    def __init__(self, ids, geni_str: str | None = None):
        super().__init__(ids)
        self.geni_str = geni_str


@dataclass
class _Entry:
    prompt: str
    plain: tuple[tuple[int, int], ...]
    cuts: tuple[int, ...]
    bounds: tuple[int, ...]
    counts: tuple[int, ...]
    img_spec: tuple | None
    tail_ids: tuple[int, ...]
    # Cumulative token count, image count, geni_str char length, and last raw token after each segment bounds[i]..bounds[i+1].
    seg_tok_ends: tuple[int, ...]
    seg_img_ends: tuple[int, ...]
    seg_geni_ends: tuple[int, ...]
    seg_last_raw: tuple[int | None, ...]
    ids: list[int]
    geni_str: str


def _join_ids(ids: list[int]) -> str:
    return ",".join(str(int(t)) for t in ids)


def _split_plain_by_bounds(plain: tuple[tuple[int, int], ...], bounds: tuple[int, ...]) -> tuple[list[tuple[int, int]], list[bool]]:
    """Return per-segment relative plain spans (only when no span crosses a cut)."""
    n_seg = len(bounds) - 1
    seg_plain: list[list[tuple[int, int]]] = [[] for _ in range(n_seg)]
    clean_cut = [True] * len(bounds)
    j = 0
    for a, b in plain:
        while j < n_seg and bounds[j + 1] <= a:
            j += 1
        if j >= n_seg or a < bounds[j] or b > bounds[j + 1]:
            # Span crosses a boundary: mark crossed interior cuts unsafe.
            for k in range(1, len(bounds) - 1):
                if a < bounds[k] < b:
                    clean_cut[k] = False
        else:
            seg_plain[j].append((a - bounds[j], b - bounds[j]))
    return seg_plain, clean_cut


def _expand_segment(ids: list[int], counts: tuple[int, ...], img_k: int, img_spec: tuple | None,
                    expand_fn, refuse_fn, prev_tok: int | None = None) -> tuple[list[int], int]:
    if img_spec is None:
        return ids, img_k
    pad, start, literal = img_spec
    out: list[int] = []
    k = img_k
    prev = prev_tok
    for t in ids:
        if t == pad and (start is None or prev == start):
            if k == len(counts):
                refuse_fn("the prompt and its images do not match")
            out.extend(expand_fn(pad, counts[k]))
            k += 1
        elif t == pad:
            out.extend(literal)
        else:
            out.append(t)
        prev = t
    return out, k


def _no_special_straddles(tok, prompt: str, bounds: tuple[int, ...], clean_cut: list[bool]) -> None:
    pat = getattr(tok, "_special_re", None)
    specials = getattr(tok, "special_tokens", None)
    if pat is None or not specials:
        return
    max_len = max((len(k) for k in specials), default=0)
    if max_len < 2:
        return
    plen = len(prompt)
    for k in range(1, len(bounds) - 1):
        if not clean_cut[k]:
            continue
        c = bounds[k]
        lo = max(0, c - max_len + 1)
        hi = min(plen, c + max_len - 1)
        for m in pat.finditer(prompt, lo, hi):
            if m.start() < c < m.end():
                clean_cut[k] = False
                break


class PromptPrefixCache:
    """Thread-safe bounded LRU caching cut-aligned tokenized prefixes and GENI strings."""

    def __init__(self, max_entries: int = 8):
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._next_id = 1
        self._tok = None
        self._gen = 0
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._gen += 1

    def _find_best_prefix(self, prompt: str, plain: tuple[tuple[int, int], ...],
                          bounds: tuple[int, ...], clean_cut: list[bool],
                          counts: tuple[int, ...], img_spec: tuple | None) -> tuple[_Entry | None, int]:
        """Return (best_entry, seg_idx) where bounds[seg_idx] is the deepest exact shared prefix."""
        best_entry: _Entry | None = None
        best_seg = 0
        n_seg = len(bounds) - 1
        for entry in reversed(self._entries.values()):
            if entry.img_spec != img_spec:
                continue
            max_k = min(n_seg, len(entry.bounds) - 1)
            # Find the deepest index k where bounds[:k+1] match and clean_cut[k] holds.
            k = 0
            while k < max_k and bounds[k + 1] == entry.bounds[k + 1]:
                k += 1
            if k == 0:
                continue
            # Step back to the deepest clean cut where prompt text, plain spans, and image counts match.
            # Binary search could miss clean_cut; linear scan backward from k is bounded by cuts (~500)
            # and usually succeeds on the very first check for appends.
            while k > best_seg:
                if not clean_cut[k]:
                    k -= 1
                    continue
                cut_pos = bounds[k]
                if cut_pos > len(entry.prompt) or prompt[:cut_pos] != entry.prompt[:cut_pos]:
                    # Walk backward via common prefix length when the prompt diverged earlier.
                    k -= 1
                    continue
                p_new = tuple(s for s in plain if s[1] <= cut_pos)
                p_old = tuple(s for s in entry.plain if s[1] <= cut_pos)
                if p_new != p_old:
                    k -= 1
                    continue
                img_end = entry.seg_img_ends[k - 1]
                if img_spec is not None and counts[:img_end] != entry.counts[:img_end]:
                    k -= 1
                    continue
                best_entry = entry
                best_seg = k
                break
        return best_entry, best_seg

    def encode(self, tok, prompt: str, plain, cuts, tail_ids: tuple[int, ...] = (),
               img_counts: tuple[int, ...] | None = None,
               img_spec: tuple | None = None,
               expand_fn=None, refuse_fn=None) -> CachedTokenIds:
        plen = len(prompt)
        plain_t = tuple(sorted((max(0, int(a)), min(plen, int(b))) for a, b in plain if max(0, int(a)) < min(plen, int(b))))
        cuts_t = tuple(sorted({int(c) for c in cuts if 0 < c < plen}))
        counts_t = tuple(img_counts) if img_counts is not None else ()
        bounds = (0, *cuts_t, plen)
        seg_plain, clean_cut = _split_plain_by_bounds(plain_t, bounds)
        _no_special_straddles(tok, prompt, bounds, clean_cut)
        # If any interior cut is crossed by a plain span or special literal, bypass segment reuse and encode whole.
        any_crossed = not all(clean_cut[1:-1])

        if any_crossed:
            if not plain_t and not cuts_t:
                raw_ids = tok.encode(prompt, parse_special=True)
            else:
                raw_ids = tok.encode(prompt, parse_special=True, plain=plain_t, cuts=cuts_t)
            exp_ids, img_k = _expand_segment(raw_ids, counts_t, 0, img_spec, expand_fn, refuse_fn)
            if img_spec is not None and img_k != len(counts_t):
                refuse_fn("the prompt and its images do not match")
            if tail_ids:
                exp_ids = exp_ids + list(tail_ids)
            return CachedTokenIds(exp_ids, _join_ids(exp_ids))

        with self._lock:
            if self._tok is not tok:
                self._entries.clear()
                self._tok = tok
                self._gen += 1
            gen = self._gen
            best_entry, best_seg = self._find_best_prefix(prompt, plain_t, bounds, clean_cut, counts_t, img_spec)
            if (best_entry is not None and best_seg == len(bounds) - 1
                    and best_seg == len(best_entry.bounds) - 1
                    and (img_spec is None or len(counts_t) == best_entry.seg_img_ends[best_seg - 1])):
                self.hits += 1
                for eid, e in list(self._entries.items()):
                    if e is best_entry:
                        self._entries.move_to_end(eid)
                        break
                if tail_ids:
                    t_str = _join_ids(list(tail_ids))
                    full_geni = (best_entry.geni_str + "," + t_str) if best_entry.geni_str else t_str
                    return CachedTokenIds(best_entry.ids + list(tail_ids), full_geni)
                return CachedTokenIds(best_entry.ids, best_entry.geni_str)
            if best_entry is not None:
                prefix_ids = list(best_entry.ids[:best_entry.seg_tok_ends[best_seg - 1]])
                prefix_geni = best_entry.geni_str[:best_entry.seg_geni_ends[best_seg - 1]]
                tok_ends = list(best_entry.seg_tok_ends[:best_seg])
                img_ends = list(best_entry.seg_img_ends[:best_seg])
                geni_ends = list(best_entry.seg_geni_ends[:best_seg])
                last_raw = list(best_entry.seg_last_raw[:best_seg])
                prev_tok = best_entry.seg_last_raw[best_seg - 1]
                img_k = best_entry.seg_img_ends[best_seg - 1]
                start_seg = best_seg
                self.hits += 1
            else:
                prefix_ids = []
                prefix_geni = ""
                tok_ends = []
                img_ends = []
                geni_ends = []
                last_raw = []
                prev_tok = None
                img_k = 0
                start_seg = 0
                self.misses += 1

        new_ids: list[int] = []
        geni_parts: list[str] = [prefix_geni] if prefix_geni else []
        geni_len = len(prefix_geni)
        for j in range(start_seg, len(bounds) - 1):
            seg_text = prompt[bounds[j]:bounds[j + 1]]
            sp = seg_plain[j]
            if sp:
                seg_raw = tok.encode(seg_text, parse_special=True, plain=sp)
            else:
                seg_raw = tok.encode(seg_text, parse_special=True)
            seg_exp, img_k = _expand_segment(seg_raw, counts_t, img_k, img_spec, expand_fn, refuse_fn, prev_tok=prev_tok)
            if seg_raw:
                prev_tok = seg_raw[-1]
            if seg_exp:
                new_ids.extend(seg_exp)
                s_str = _join_ids(seg_exp)
                if geni_len > 0:
                    geni_parts.append(",")
                    geni_len += 1
                geni_parts.append(s_str)
                geni_len += len(s_str)
            tok_ends.append(len(prefix_ids) + len(new_ids))
            img_ends.append(img_k)
            geni_ends.append(geni_len)
            last_raw.append(prev_tok)

        if img_spec is not None and img_k != len(counts_t):
            refuse_fn("the prompt and its images do not match")

        base_ids = prefix_ids + new_ids
        base_geni = "".join(geni_parts)

        entry = _Entry(
            prompt=prompt,
            plain=plain_t,
            cuts=cuts_t,
            bounds=bounds,
            counts=counts_t,
            img_spec=img_spec,
            tail_ids=(),
            seg_tok_ends=tuple(tok_ends),
            seg_img_ends=tuple(img_ends),
            seg_geni_ends=tuple(geni_ends),
            seg_last_raw=tuple(last_raw),
            ids=base_ids,
            geni_str=base_geni,
        )
        with self._lock:
            if self._tok is tok and self._gen == gen:
                eid = self._next_id
                self._next_id += 1
                self._entries[eid] = entry
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)

        if tail_ids:
            full_ids = base_ids + list(tail_ids)
            t_str = _join_ids(list(tail_ids))
            full_geni = (base_geni + "," + t_str) if base_geni else t_str
            return CachedTokenIds(full_ids, full_geni)
        return CachedTokenIds(base_ids, base_geni)
