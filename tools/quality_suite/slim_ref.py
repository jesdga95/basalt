"""Shrink a reference file: keep only rows whose target token has the given role(s) and optionally tighten the top-K cut.
  slim_ref.py in.safetensors out.safetensors [--roles 1] [--tau 1e-6] [--cap 256]
Rows of other roles become empty (tokens and roles stay, so conversations and positions are unchanged)."""
import argparse, json, numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--roles", default="1"); ap.add_argument("--tau", type=float, default=1e-6); ap.add_argument("--cap", type=int, default=256)
a = ap.parse_args(); keep_roles = {int(x) for x in a.roles.split(",")}
with safe_open(a.inp, "np") as f:
    meta = dict(f.metadata() or {})
    t = {name: f.get_tensor(name) for name in f.keys() if name not in ("topk_lp", "topk_ids", "leftover")}
    ro, roles = t["row_off"], t["roles"]; n = len(roles)
    width = np.diff(ro)
    width[:-1] *= np.isin(roles[1:], list(keep_roles))
    width[-1:] = 0
    rows = np.flatnonzero(width)
    if not len(rows): ap.error("no stored rows for the selected roles")
    # Read contiguous runs of selected rows without loading the other roles' top-K data.
    runs = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
    for name in ("topk_ids", "topk_lp"):
        data = f.get_slice(name)
        t[name] = np.concatenate([data[int(ro[r[0]]):int(ro[r[-1] + 1])] for r in runs])

starts = np.cumsum(width) - width
left_o, lens = np.zeros(n, np.float32), np.zeros(n, np.int64)
keep = np.zeros(len(t["topk_lp"]), bool)
# Batch equal widths so each cumulative sum starts at zero, without padding short rows.
rows = rows[np.argsort(width[rows], kind="stable")]
for group in np.split(rows, np.flatnonzero(np.diff(width[rows])) + 1):
    w = width[group[0]]
    cols = np.arange(w)
    batch = max(1, (1 << 18) // w)
    for start in range(0, len(group), batch):
        r = group[start:start + batch]
        idx = starts[r, None] + cols
        c = np.exp(t["topk_lp"][idx], dtype=np.float64)
        np.cumsum(c, axis=1, out=c)
        k = np.minimum((c < 1 - a.tau).sum(axis=1) + 1, min(w, a.cap))
        lens[r] = k
        left_o[r] = np.fmax(0.0, 1.0 - c[np.arange(len(r)), k - 1])
        keep[idx] = cols < k[:, None]
t["row_off"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
t["leftover"] = left_o
if not keep.all():
    t["topk_ids"] = t["topk_ids"][keep]; t["topk_lp"] = t["topk_lp"][keep]
meta["slimmed"] = json.dumps(dict(roles=sorted(keep_roles), tau=a.tau, cap=a.cap))
save_file(t, a.out, metadata=meta)
print("rows", int((lens > 0).sum()), "entries", len(t["topk_ids"]), "mean k %.1f" % (len(t["topk_ids"]) / max(1, (lens > 0).sum())))
