"""Whether an engine may be held asleep: the RAM its GPU state would take and the floor that leaves."""
from __future__ import annotations

import ctypes
import os

from serve.service_core import RamShort
from serve.util import vram


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _windows_available_ram_mib() -> int | None:
    """Available physical RAM on Windows in MiB via GlobalMemoryStatusEx; None elsewhere or on failure."""
    if os.name != "nt":
        return None
    try:
        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(stat)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return int(stat.ullAvailPhys >> 20)
    except Exception:
        return None


def meminfo_mib(field: str) -> int | None:
    """A field of /proc/meminfo in MiB; None where there is no such file."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) >> 10
    except (OSError, ValueError, IndexError):
        pass
    return None


def arc_evictable_mib() -> int:
    """What the ZFS cache gives back on demand, in MiB; 0 without ZFS (as platform::arc_evictable_bytes)."""
    try:
        with open("/proc/spl/kstat/zfs/arcstats", encoding="ascii") as f:
            stats = {w[0]: int(w[2]) for w in map(str.split, f) if len(w) == 3 and w[2].isdigit()}
        size, minimum = stats["size"], stats["c_min"]
        clean = min(size, sum(stats[f"{kind}_evictable_{what}"] for kind in ("mru", "mfu") for what in ("data", "metadata")))
    except (OSError, ValueError, KeyError):
        return 0
    return (clean if size - clean >= minimum else max(0, size - minimum)) >> 20


def available_ram_mib() -> int | None:
    """Available host RAM in MiB (/proc/meminfo + evictable ZFS ARC on Linux, GlobalMemoryStatusEx on Windows)."""
    avail = meminfo_mib("MemAvailable")
    if avail is not None:
        return avail + arc_evictable_mib()
    return _windows_available_ram_mib()


class ServiceSleep:
    """Service's sleep checks."""

    def park_refusal(self, floor_mib: int) -> ValueError | None:
        """Why this engine may not be held asleep (RAM): the sleep's own margin, and the RAM floor once its state is
        in RAM; None when it may."""
        why = self._sleep_fits()
        if why is not None:
            return why
        avail, state = available_ram_mib(), self._gpu_state_mib()
        if avail is not None and state is not None and avail - state < floor_mib:
            return RamShort(avail, state, floor_mib, floor=True)
        return None

    def _sleep_fits(self) -> ValueError | None:
        """Whether the GPU memory the engine still holds fits in RAM with the margin left; None if so, else why not
        (a RamShort carrying the numbers)."""
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        used = vram.process_mib(pid) if pid else None    # the engine's own memory: what the driver moves to RAM
        if used is None:
            used = self.used_vram_mib()
        avail = available_ram_mib()
        if used is None or avail is None:
            return None if avail is not None else ValueError("RAM unreadable")
        if avail - used < self.SLEEP_RAM_MARGIN_MIB:
            return RamShort(avail, used, self.SLEEP_RAM_MARGIN_MIB)
        return None
