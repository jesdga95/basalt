"""Reference file -> llama_project request (token sequences + scored rows with the reference top-K ids)."""
import os, struct, sys, numpy as np
from safetensors import safe_open
from common import smoke_convs

ROWS_PER_BLOCK = 1024

if len(sys.argv) < 3: sys.exit("usage: make_req.py REF.safetensors OUT.bin [--smoke]")
ref, out = sys.argv[1], sys.argv[2]
smoke = "--smoke" in sys.argv
if os.path.exists(out) and os.path.samefile(ref, out): sys.exit("the request cannot overwrite the reference")
with safe_open(ref, "np") as f, open(out, "wb") as o:
    off, ro = f.get_tensor("conv_off"), f.get_tensor("row_off")
    tokens, ids = f.get_tensor("tokens"), f.get_slice("topk_ids")
    convs = smoke_convs(off) if smoke else range(len(off) - 1)
    o.write(struct.pack("<i", len(convs)))
    for c in convs:
        a, b = int(off[c]), int(off[c + 1])
        o.write(struct.pack("<i", b - a)); o.write(tokens[a:b].astype("<i4", copy=False))
        sizes = np.diff(ro[a:b + 1])
        rows = np.flatnonzero(sizes > 0)
        o.write(struct.pack("<i", len(rows)))
        # Bound the buffer for long conversations. Each stored row starts with its position and length.
        for start in range(0, len(rows), ROWS_PER_BLOCK):
            r = rows[start:start + ROWS_PER_BLOCK]
            lo, hi = int(ro[a + r[0]]), int(ro[a + r[-1] + 1])
            headers = np.column_stack((r, sizes[r])).ravel()
            starts = np.repeat(ro[a + r] - lo, 2)
            o.write(np.insert(ids[lo:hi].astype("<i4", copy=False), starts, headers))
