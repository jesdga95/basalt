"""The request key `cache_slot`: which kind of engine slot serves the request.

"side" asks for the side slot (the engine's --side-context), a short slot kept for small calls beside the
conversations; "main" (or no key) the conversations' slots. A request for the side slot that does not fit it, or a
server whose engine has none, is served by the ordinary slots."""
from __future__ import annotations

KEY = "cache_slot"
KINDS = ("main", "side")


def check_cache_slot(req: dict) -> None:
    """ValueError for a `cache_slot` that is not "main" or "side" (a 400 before the answer starts)."""
    value = req.get(KEY)
    if value is not None and value not in KINDS:
        raise ValueError(f'{KEY}: "side" (the side slot) or "main", not {value!r}')
