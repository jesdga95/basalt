"""The label rules the pr-labels sweep applies: pure functions of a pull request's fields.

Each rule returns the labels to add and the labels to remove for one PR, judged from what the sweep can read
without running anything: the title, the branch, the mergeable state, the changed files and the description.
A label the rule stops matching is removed, so a PR that moves area or drops its model loses the label on the
next tick. `rebase-needed` is not here: the sweep keeps that one inline because it also logs it.

    python3 -m pytest tools/test_pr_label_rules.py
"""
import datetime
import re

# The title convention is "area: what it does" (CONTRIBUTING.md); the area is the part before the first colon,
# at most 20 characters in, and it must be one of these to become a label.
AREAS = {"serve", "convert", "tests", "ci", "docs", "platform", "kernels", "core", "bench", "build", "tools"}
# One label per model in cmake/models.cmake's BASALT_BUILTIN_MODELS; the paths a change under a model touches.
MODELS = ["qwen4exp", "deepseek41", "qwen35", "qwen35moe", "hy4flash", "inkling2", "ernie55", "gemma4", "glm5next"]
MODEL_DIRS = ("src/models/{m}/", "include/basalt/models/{m}/", "tests/models/{m}/", "tests/data/{m}/", "data/bench/{m}/")
# The description's own word for the platform it was verified on (CONTRIBUTING promises the label).
WINDOWS_RE = re.compile(r"\bwindows\b", re.I)
AREA_RE = re.compile(r"^\s*([A-Za-z][\w-]*|[\w -]{1,16})\s*:", re.M)


def _area(title):
    m = AREA_RE.search(title or "")
    return m.group(1).strip().lower().replace(" ", "") if m else None


def area_labels(title, current):
    """The area label the title prefix names, if it is a known area, plus the others to drop."""
    area = _area(title)
    want = {area} if area in AREAS else set()
    have = {l for l in current if l in AREAS}
    return want - have, have - want


def model_labels(files, current):
    """One label per model whose directories a change touches, read from the changed file list."""
    want, have = set(), set()
    for f in files:
        for m in MODELS:
            if any(f.startswith(d.format(m=m)) for d in MODEL_DIRS):
                want.add("model/" + m)
    have = {l for l in current if l.startswith("model/")}
    return want - have, have - want


def windows_labels(body, current):
    have = {"windows"} & current
    return ({"windows"} - have, have) if WINDOWS_RE.search(body or "") else (set(), have)


def stale_labels(updated_at, current, days):
    """`stale-pr` when the PR has sat untouched for `days` or more: an hours-old ISO timestamp string."""
    try:
        when = datetime.datetime.fromisoformat((updated_at or "").replace("Z", "+00:00"))
    except ValueError:
        return set(), ({"stale-pr"} & current)
    age = (datetime.datetime.now(datetime.timezone.utc) - when).days
    if age >= days:
        return {"stale-pr"} - current, current
    return set(), {"stale-pr"} & current


def rules_for(pr, files, days=14):
    """Every rule's (add, remove) for one PR: a dict of label -> True to add / False to remove."""
    current = {l["name"] for l in pr.get("labels", [])}
    title = pr.get("title") or ""
    if title.lower().startswith("community:"):
        return {}   # the community-* labels belong to the community gate alone
    add, remove = set(), set()
    for want, drop in (
        area_labels(title, current),
        model_labels(files, current),
        windows_labels(pr.get("body") or "", current),
        stale_labels(pr.get("updated_at"), current, days),
    ):
        add |= want
        remove |= drop
    return {**{l: True for l in add - remove}, **{l: False for l in remove - add}}