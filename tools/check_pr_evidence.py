"""Deterministic checks of a pull request's evidence, the way CONTRIBUTING.md defines it.

A PR that claims a performance or quality gain must carry verifiable evidence: the candidate and baseline
revisions, the GPU power limit the numbers were measured at, the raw output or a durable artifact link, and,
for changed numerics, the quality-suite result. This tool reads a PR body (stdin or a file) and prints JSON:

    {"perf_claim": bool, "quality_claim": bool, "missing": [str, ...]}

`missing` is empty when nothing is claimed or everything a claim needs is present. Every rule is a pure
function of the body text: no network, no git. The sweep workflow (ci-gate) turns a non-empty `missing`
into a label and one edited comment; nothing here merges or blocks.

    python3 tools/check_pr_evidence.py < pr_body.md
    python3 tools/check_pr_evidence.py body.md
"""
import json
import re
import sys

# A performance claim is a measured speed number in the body: tok/s, t/s, ms per decode window, passes/s, GB/s.
PERF_PATTERNS = [
    re.compile(r"\d[\d,.]*\s*(?:tok/s|tokens?/s|t/s)\b", re.I),
    re.compile(r"\b(?:pp\d+|prefill)\D{0,40}\d[\d,.]*\s*(?:t/s|tok/s)\b", re.I),
    re.compile(r"\bms\s*/\s*(?:decode\s*)?window\b", re.I),
    re.compile(r"\bpasses/s\b", re.I),
    re.compile(r"\b\d[\d,.]*\s*GB/s\b", re.I),
]
# A quality claim is a quality-suite number: KLD, top-1 agreement, PPL ratio.
QUALITY_PATTERNS = [
    re.compile(r"\bKLD\b", re.I),
    re.compile(r"\btop-?1\b[^.]{0,40}\b(?:agree|agreement)\b", re.I),
    re.compile(r"\bPPL\b[^.]{0,30}\bratio\b", re.I),
]
# The candidate and baseline revisions: a sha pair ("A...B", "A -> B", "A vs B") or two full-length shas, or the
# quality dataset's reference names.
SHA = r"[0-9a-f]{7,40}"
REVISION_PATTERNS = [
    re.compile(rf"\b{SHA}\s*(?:\.\.\.|->|→|vs\.?|against)\s*{SHA}\b", re.I),
    re.compile(rf"\b{SHA}\b[^.]{{0,80}}\b{SHA}\b", re.I),
    re.compile(r"\b(?:candidate|baseline|base|before|after)\s+(?:build\s+|revision\s+|commit\s+)?`?" + SHA + "`?", re.I),
]
# The power limit: a wattage (300 W, 360W, "power limit 180 W").
POWER_PATTERN = re.compile(r"\b\d{2,4}\s*(?:W|watt)\b|\bpower limit\b[^.\n]{0,20}\d{2,4}\s*w\b", re.I)
# Raw output or a durable artifact: a link (artifact, release, gist, log) or a fenced block that is not prose.
LINK_PATTERN = re.compile(r"\]\(https?://[^\s)]+\)|https?://\S+", re.I)
RAW_OUTPUT_PATTERN = re.compile(r"```[^\n]*\n(.|\n)*?```")
# An explicit statement that no number of this kind moved: "no kernel changes", "no KLD run", "nothing numeric".
NONE_PERF_PATTERN = re.compile(
    r"\bno (?:kernel|hot-path|numeric|arithmet\w+)[^.]{0,60}\b(?:chang|moved|touch)\w*\b"
    r"|\b(?:measur\w+|would measure) nothing\b"
    r"|\bA decode-window measurement would measure nothing\b", re.I)
# A statement that no quality run happened, in the forms real bodies use: "no KLD run", "no KLD/PPL run",
# "no kernel microbench, performance comparison or KLD run was performed", "no numerics; nothing numeric".
NONE_QUALITY_PATTERN = re.compile(
    r"\bno (?:numeric|numerics|arithmet\w+|KLD)\b[^.]{0,60}\b(?:chang|moved|to pair|path)\w*\b"
    r"|\b(?:no|not) [^.\n]{0,80}\bKLD(?:/PPL)? run\b"
    r"|\bnothing numeric\b", re.I)
# A quality-suite result beyond the word KLD: numbers with error bars, the suite command, or the published datasets.
QUALITY_RESULT_PATTERNS = [
    re.compile(r"\b(?:mean|±|\+/-|error bar)\b[^.\n]{0,60}\b\d+\.\d+", re.I),
    re.compile(r"\bquality_suite\b|\bbasalt_score\b|--smoke\b|\bppl_gate\b", re.I),
    re.compile(r"jesdga/basalt-(?:quality|kld)[^)\s]*", re.I),
]


def _has(patterns, text):
    return any(p.search(text) for p in patterns)


def check(body):
    """The evidence check on one PR body. Returns {"perf_claim", "quality_claim", "missing"}."""
    missing = []
    perf = _has(PERF_PATTERNS, body)
    quality = _has(QUALITY_PATTERNS, body)
    if perf and not NONE_PERF_PATTERN.search(body):
        if not _has(REVISION_PATTERNS, body):
            missing.append("a performance claim needs the candidate and baseline revisions (e.g. `7240c5f1e...candidate`)")
        if not POWER_PATTERN.search(body):
            missing.append("a performance claim needs the GPU power limit the numbers were measured at (e.g. `360 W`)")
        if not (LINK_PATTERN.search(body) or RAW_OUTPUT_PATTERN.search(body)):
            missing.append("a performance claim needs the raw output or a durable artifact link so reviewers can check it")
    if quality and not NONE_QUALITY_PATTERN.search(body):
        if not any(p.search(body) for p in QUALITY_RESULT_PATTERNS):
            missing.append("a quality claim needs the quality-suite result: mean KLD, top-1 agreement and PPL ratio with error bars, the command, or the published datasets")
    return {"perf_claim": perf, "quality_claim": quality, "missing": missing}


def main(argv):
    if len(argv) > 2:
        print(__doc__, file=sys.stderr)
        return 2
    body = open(argv[1], encoding="utf-8").read() if len(argv) == 2 else sys.stdin.read()
    print(json.dumps(check(body), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))