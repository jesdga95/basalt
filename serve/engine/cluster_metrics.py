"""Cached native worker samples. No network requests or per-browser collectors."""
from __future__ import annotations

import collections
import copy
import json
import math
import threading
import time

GPU_FIELDS = ("util", "power", "temp", "mem_used", "sm_clock", "mem_clock")
STALE_S = 3.5


def _uint(value, maximum=2**64-1):
    return type(value) is int and 0 <= value <= maximum


def _reading(value):
    return value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0)


def _valid(data):
    if not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != 1 or not isinstance(data.get("epoch"), str):
        return False
    nodes = data.get("nodes")
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 64 or not 1 <= len(data["epoch"]) <= 96:
        return False
    ids = set()
    for n in nodes:
        if not isinstance(n, dict) or not _uint(n.get("host"), 2**32-1) or n["host"] in ids:
            return False
        ids.add(n["host"])
        if n.get("state") not in ("loading", "ready", "busy", "failed", "stopped") or not _uint(n.get("age_ms")):
            return False
        for key in ("cpu_rows", "gpu_rows", "batches", "rpc_us", "tx_bytes", "rx_bytes", "round_trip_us",
                    "prepare_us", "submit_us", "drain_us", "failures", "cancellations"):
            if not _uint(n.get(key)):
                return False
        if type(n.get("ready")) is not bool or type(n.get("in_flight")) is not bool or not _uint(n.get("queued"), 1):
            return False
        if not isinstance(n.get("pools"), list) or len(n["pools"]) > 65:
            return False
        for p in n["pools"]:
            if not isinstance(p, dict) or type(p.get("gpu")) is not int or not -1 <= p["gpu"] < 64:
                return False
            if any(not _uint(p.get(k)) for k in ("experts", "bytes", "reserved")):
                return False
        if "hardware" not in n:
            return False
        hw = n["hardware"]
        if hw is None:
            continue
        if not isinstance(hw, dict) or not _uint(hw.get("sequence")) or not _uint(hw.get("threads"), 65536):
            return False
        if any(not _reading(hw.get(k)) for k in ("cpu", "ram_total", "ram_available")):
            return False
        gs = hw.get("gpus")
        if not isinstance(gs, list) or len(gs) > 64:
            return False
        indices, uuids = set(), set()
        for g in gs:
            if not isinstance(g, dict) or not _uint(g.get("index"), 63) or g["index"] in indices:
                return False
            indices.add(g["index"])
            for k in ("name", "uuid"):
                if not isinstance(g.get(k), str) or len(g[k]) > 96 or any(ord(c) < 32 for c in g[k]):
                    return False
            if g["uuid"] and g["uuid"] in uuids:
                return False
            uuids.add(g["uuid"])
            if any(not _reading(g.get(k)) for k in (*GPU_FIELDS, "mem_total", "power_limit")):
                return False
    return _uint(data.get("coordinator_host"), 2**32-1) and data["coordinator_host"] in ids


class ClusterMetrics:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.data = None
        self.received = {}
        self.history = {}
        self.counters = {}
        self.rates = {}
        self.known = {}
        self.bucket = None
        self.awaiting = False

    def begin(self):
        with self.lock:
            self.awaiting = True

    def feed(self, line):
        if not line.startswith("XCLUSTER ") or len(line) > 4 << 20:
            return False
        try:
            data = json.loads(line[9:])
            if not _valid(data):
                return False
        except (ValueError, TypeError, OverflowError, RecursionError):
            return False
        now = self.clock()
        with self.lock:
            if self.data is None or data["epoch"] != self.data["epoch"]:
                self.received, self.history, self.counters, self.rates = {}, {}, {}, {}
                self.bucket = None
            for n in data["nodes"]:
                previous = self.received.get(n["host"])
                if previous and n["hardware"] is not None and n["hardware"]["sequence"] < previous[0]:
                    return False
            self.known = {host: hw for host, hw in self.known.items() if any(n["host"] == host for n in data["nodes"])}
            for n in data["nodes"]:
                host, hw = n["host"], n["hardware"]
                if hw is None:
                    continue
                if hw["gpus"]:
                    self.known[host] = {"sequence": 0, "threads": hw["threads"], "cpu": None,
                                        "ram_total": hw["ram_total"], "ram_available": None,
                                        "gpus": [{**{k: g.get(k) for k in ("index", "name", "uuid", "mem_total", "power_limit")},
                                                  **dict.fromkeys(GPU_FIELDS)} for g in hw["gpus"]]}
                seq = hw["sequence"]
                previous = self.received.get(host)
                if previous is None or seq > previous[0]:
                    self.received[host] = (seq, now - n["age_ms"] / 1000)
                prev = self.counters.get(host)
                if prev and now > prev[0] and n["batches"] >= prev[1]["batches"]:
                    self.rates[host] = {k + "_s": (n[k] - prev[1][k]) / (now - prev[0])
                                        for k in ("cpu_rows", "gpu_rows", "tx_bytes", "rx_bytes")}
                if prev is None or now - prev[0] >= 0.8:
                    self.counters[host] = (now, n)
            self.data, self.awaiting = data, False
        return True

    def snapshot(self, online=True):
        now = self.clock()
        with self.lock:
            if self.data is None:
                return None
            data = copy.deepcopy(self.data)
            fresh_nodes = fresh_gpus = total_gpus = 0
            power, vram, total_vram, temperatures, utilization, cpus = [], [], [], [], [], []
            sample = int(now) != self.bucket
            for n in data["nodes"]:
                host, hw = n["host"], n["hardware"]
                if hw is None and host in self.known:
                    hw = n["hardware"] = copy.deepcopy(self.known[host])
                elif hw is not None and not hw["gpus"] and host in self.known:
                    hw["gpus"] = copy.deepcopy(self.known[host]["gpus"])
                seen = self.received.get(host)
                age = max(0, now - seen[1]) if seen else None
                n["age_s"] = age
                healthy = online and not self.awaiting and n["state"] in ("loading", "ready", "busy")
                fresh = healthy and age is not None and age <= STALE_S
                n["health"] = "fresh" if fresh else "stale" if healthy else "offline"
                n.update(self.rates.get(host, {}))
                if not fresh:
                    n["ready"] = False
                    n["in_flight"] = None
                    n["queued"] = None
                    for k in ("cpu_rows_s", "gpu_rows_s", "tx_bytes_s", "rx_bytes_s"):
                        n[k] = None
                fresh_nodes += int(fresh)
                if fresh and hw and hw.get("cpu") is not None and hw["threads"]:
                    cpus.append((hw["cpu"], hw["threads"]))
                if hw is None:
                    n["history"] = {"gpus": []}
                    continue
                hw["ram_used"] = (hw["ram_total"] - hw["ram_available"]
                                  if hw["ram_total"] is not None and hw["ram_available"] is not None else None)
                if not fresh:
                    hw["cpu"] = hw["ram_used"] = hw["ram_available"] = None
                histories = []
                for g in hw["gpus"]:
                    total_gpus += 1
                    gpu_fresh = fresh and (g.get("util") is not None or g.get("mem_used") is not None)
                    fresh_gpus += int(gpu_fresh)
                    if not fresh:
                        for k in GPU_FIELDS:
                            g[k] = None
                    if g.get("mem_total") is not None:
                        total_vram.append(g["mem_total"])
                    for values, key in ((power, "power"), (vram, "mem_used"), (temperatures, "temp"), (utilization, "util")):
                        if fresh and g.get(key) is not None:
                            values.append(g[key])
                    key = (host, g["index"])
                    h = self.history.setdefault(key, {k: collections.deque(maxlen=60) for k in GPU_FIELDS})
                    if sample:
                        previous_bucket = self.bucket if self.bucket is not None else int(now)
                        missing = min(59, max(0, int(now) - previous_bucket - 1))
                        for k in GPU_FIELDS:
                            h[k].extend([None] * missing)
                            h[k].append(g.get(k))
                    histories.append({"index": g["index"], **{k: list(v) for k, v in h.items()}})
                n["history"] = {"gpus": histories}
            if sample:
                self.bucket = int(now)
            data["summary"] = {"fresh_nodes": fresh_nodes, "total_nodes": len(data["nodes"]),
                               "fresh_gpus": fresh_gpus, "total_gpus": total_gpus,
                               "partial": fresh_nodes != len(data["nodes"]) or fresh_gpus != total_gpus,
                               "power_w": sum(power) if power else None,
                               "vram_used": sum(vram) if vram else None,
                               "vram_total": sum(total_vram) if total_vram else None,
                               "mean_gpu_util": sum(utilization) / len(utilization) if utilization else None,
                               "cpu": sum(v * n for v, n in cpus) / sum(n for _, n in cpus) if cpus else None,
                               "sampled_gpu_count": len(utilization),
                               "max_temp": max(temperatures) if temperatures else None}
            return data
