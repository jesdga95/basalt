"""Zero-contamination gate: the loopedqwen `BenchmarkDedup` logic, verbatim semantics.

  _norm_text   lowercase word tokens joined by single spaces
  exact match  sha256 of the normalized text
  8-grams      up to 60 sampled per benchmark prompt; contaminated when hits >= 4 or hits/len >= 0.25

Applied (plan §2.4) to (a) task-pool prompts before sampling, (b) the prompt as sent, (c) teacher-corrected
solutions.  Benchmark prompt sets are loaded from local files only; nothing is downloaded here.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

WORD_RE = re.compile(r"[a-z0-9_]+")

HITS_MIN = 4
HIT_RATIO = 0.25
SAMPLE_GRAMS = 60
NGRAM_N = 8
MIN_NORM_CHARS = 20


def norm_text(s: str) -> str:
    return " ".join(WORD_RE.findall(s.lower()))


def ngrams(norm_s: str, n: int = NGRAM_N) -> Set[str]:
    toks = norm_s.split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class BenchmarkDedup:
    """Benchmark prompt index: exact normalized hash + sampled 8-gram overlap."""

    def __init__(
        self,
        hits_min: int = HITS_MIN,
        hit_ratio: float = HIT_RATIO,
        sample_grams: int = SAMPLE_GRAMS,
    ):
        self.exact_hashes: Set[str] = set()
        self.ngram_index: Set[str] = set()
        self.n_loaded = 0
        self.sources: Dict[str, int] = {}
        self.hits_min = hits_min
        self.hit_ratio = hit_ratio
        self.sample_grams = sample_grams

    def add_prompt(self, text: str) -> bool:
        """Index one benchmark prompt; returns False when it was too short to index."""
        if not text or len(text) < MIN_NORM_CHARS:
            return False
        ns = norm_text(text)
        if len(ns) < MIN_NORM_CHARS:
            return False
        self.exact_hashes.add(hashlib.sha256(ns.encode()).hexdigest())
        grams = list(ngrams(ns, NGRAM_N))
        if len(grams) > self.sample_grams:
            step = max(1, len(grams) // self.sample_grams)
            grams = grams[::step]
        self.ngram_index.update(grams)
        self.n_loaded += 1
        return True

    def add_rows(self, rows: Iterable[Dict[str, Any]], source: str = "") -> int:
        added = 0
        for row in rows:
            for k in ("prompt", "question", "problem", "text", "content", "instruction", "canonical_solution"):
                v = row.get(k)
                if isinstance(v, str) and self.add_prompt(v):
                    added += 1
        if source:
            self.sources[source] = self.sources.get(source, 0) + added
        return added

    def is_contaminated(self, prompt: str) -> bool:
        ns = norm_text(prompt)
        if not ns:
            return True
        if hashlib.sha256(ns.encode()).hexdigest() in self.exact_hashes:
            return True
        grams = ngrams(ns, NGRAM_N)
        if len(grams) >= 6:
            hits = sum(1 for g in grams if g in self.ngram_index)
            if hits >= self.hits_min or (hits / len(grams)) >= self.hit_ratio:
                return True
        return False

    def overlap(self, prompt: str) -> Tuple[int, int]:
        """(hits, n_grams) for diagnostics; empty n_grams means the text was too short to score."""
        grams = ngrams(norm_text(prompt), NGRAM_N)
        return sum(1 for g in grams if g in self.ngram_index), len(grams)

    def stats(self) -> Dict[str, Any]:
        return {
            "n_strings_indexed": self.n_loaded,
            "n_exact_hashes": len(self.exact_hashes),
            "n_8grams": len(self.ngram_index),
            "sources": dict(self.sources),
            "hits_min": self.hits_min,
            "hit_ratio": self.hit_ratio,
        }


def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def load_benchmark_dir(directory: Path | str, dedup: Optional[BenchmarkDedup] = None) -> BenchmarkDedup:
    """Index every `*.jsonl` / `*.json` (list-of-rows or one object per line) under `directory`.

    A missing directory is an empty index (the gate then passes everything) and is recorded in stats.
    """
    d = Path(directory)
    dedup = dedup if dedup is not None else BenchmarkDedup()
    if not d.exists():
        dedup.sources.setdefault("missing:" + str(d), 0)
        return dedup
    for p in sorted(d.glob("*.jsonl")):
        dedup.add_rows(load_jsonl_rows(p), source=p.name)
    for p in sorted(d.glob("*.json")):
        try:
            payload = json.loads(p.read_text(errors="ignore"))
        except json.JSONDecodeError:
            continue
        rows = payload if isinstance(payload, list) else [payload] if isinstance(payload, dict) else []
        dedup.add_rows([r for r in rows if isinstance(r, dict)], source=p.name)
    return dedup


def posthoc_check(items: Sequence[Dict[str, Any]], dedup: BenchmarkDedup) -> Dict[str, Any]:
    """Re-run the gate over final items (their prompt and corrected answer text)."""
    rejected: List[Dict[str, Any]] = []
    for i, item in enumerate(items):
        for field in ("prompt", "answer"):
            text = item.get(field) or ""
            if text and dedup.is_contaminated(text):
                rejected.append({"index": i, "field": field, "prompt_sha256": item.get("meta", {}).get("prompt_sha256")})
                break
    return {"n_items": len(items), "n_rejected": len(rejected), "examples": rejected[:20]}
