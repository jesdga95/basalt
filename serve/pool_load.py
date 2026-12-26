"""Cold pool startup and memory admission."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from serve.service_sleep import available_ram_mib


def _cgroup_remaining_mib() -> int | None:
    """Smallest remaining headroom across the process's cgroup v2 hierarchy."""
    root = Path("/sys/fs/cgroup")
    try:
        groups = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
        rel = next((line[3:].lstrip("/") for line in groups if line.startswith("0::")), None)
        if rel is None:
            return None
        if ".." in Path(rel).parts:
            return 0
        current = root / rel
        caps = []
        while current != root or (current / "memory.max").exists():
            limit = (current / "memory.max").read_text().strip()
            if limit != "max":
                used = int((current / "memory.current").read_text())
                caps.append(max(0, int(limit) - used) // 1048576)
            if current == root:
                break
            current = current.parent
        return min(caps, default=None)
    except (OSError, ValueError):
        return 0   # unknown headroom keeps starts serial


def parallel_loads_admitted(new, replicas) -> bool:
    """Budget a private pack for every replica. Sharing depends on native placement and may fall back."""
    if len(replicas) < 2 or not sys.platform.startswith("linux") or sys.stderr.isatty():
        return False
    if any(getattr(replica, "before_load", None) for replica in replicas):
        return False
    # a Service's model is its alias, not the file: the path lives on the engine (or the caller)
    each = None
    for path in (getattr(getattr(replicas[0], "engine", None), "model_path", None),
                 getattr(new, "model_path", None), new.model):
        if path and os.path.exists(path):
            each = os.path.getsize(path)
            break
    if each is None:
        return False
    avail = available_ram_mib()
    capped = _cgroup_remaining_mib()
    if capped is not None:
        avail = capped if avail is None else min(avail, capped)
    needed = each * len(replicas)
    return avail is not None and avail * 1048576 >= needed


def load_replicas_parallel(replicas, loaded) -> None:
    """Register each start for the router's usual rollback. The executor joins before errors escape."""
    with ThreadPoolExecutor(max_workers=len(replicas), thread_name_prefix="pool-load") as pool:
        futures = []
        for replica in replicas:
            futures.append(pool.submit(replica.load))
            loaded.append(replica)
        for future in futures:
            future.result()
