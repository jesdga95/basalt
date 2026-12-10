"""Prometheus text exposition format (0.0.4) for GET /metrics.

Every metric is named basalt_* in Prometheus's own convention (underscores, the unit in the name, _total on counters);
a dashboard built for another engine's names maps onto them with relabeling rules.
"""
from __future__ import annotations

import math

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
E2E_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0)
TPOT_BUCKETS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
IMAGE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0)
STATES = ("idle", "reading", "generating", "loading", "asleep", "unloaded")


class Histogram:
    """Cumulative Prometheus histogram with fixed upper bounds."""

    def __init__(self, buckets: tuple[float, ...]):
        self.buckets = buckets
        self.counts = [0] * (len(buckets) + 1)
        self.sum = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        if not math.isfinite(value) or value < 0:
            return
        self.sum += value
        self.count += 1
        for i, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[i] += 1
        self.counts[-1] += 1

    def snapshot(self) -> tuple[tuple[float, ...], list[int], float, int]:
        return self.buckets, list(self.counts), self.sum, self.count


class PromStats:
    """Per-service cumulative counters and latency histograms for Prometheus."""

    def __init__(self):
        self.ttft = Histogram(TTFT_BUCKETS)
        self.e2e = Histogram(E2E_BUCKETS)
        self.tpot = Histogram(TPOT_BUCKETS)
        self.finished: dict[str, int] = {}
        self.drafts_offered = 0
        self.drafts_accepted = 0
        # image input, since start: a request's pictures, how many the cache answered, and the encoder's time
        self.images = 0
        self.image_hits = 0
        self.image_tokens = 0
        self.image_refusals = 0
        self.image_encode = Histogram(IMAGE_BUCKETS)
        self.videos = 0
        self.video_tokens = 0

    def record(self, *, finish: str, ttft_s: float | None, duration_s: float | None,
               decode_ms: float | None, output_tokens: int,
               drafts_offered: int | None, drafts_accepted: int | None) -> None:
        reason = finish or "unknown"
        self.finished[reason] = self.finished.get(reason, 0) + 1
        if ttft_s is not None:
            self.ttft.observe(ttft_s)
        if duration_s is not None:
            self.e2e.observe(duration_s)
        if output_tokens > 0 and decode_ms is not None and decode_ms > 0:
            self.tpot.observe((decode_ms / 1000.0) / output_tokens)
        if drafts_offered:
            self.drafts_offered += int(drafts_offered)
        if drafts_accepted:
            self.drafts_accepted += int(drafts_accepted)

    def record_image(self, *, images: int, hits: int, tokens: int, seconds: float, refusals: int = 0,
                     videos: int = 0, video_tokens: int = 0) -> None:
        """One request's image figures: the pictures it asked for, the cache's answers, the tokens, the encoder's
        seconds over the pictures it encoded, and the pictures it refused; and the same for its videos."""
        self.images += max(0, int(images))
        self.image_hits += max(0, int(hits))
        self.image_tokens += max(0, int(tokens))
        self.image_refusals += max(0, int(refusals))
        self.videos += max(0, int(videos))
        self.video_tokens += max(0, int(video_tokens))
        if seconds > 0:
            self.image_encode.observe(seconds)

    def snapshot(self) -> dict:
        return {
            "ttft": self.ttft.snapshot(),
            "e2e": self.e2e.snapshot(),
            "tpot": self.tpot.snapshot(),
            "finished": dict(self.finished),
            "drafts_offered": self.drafts_offered,
            "drafts_accepted": self.drafts_accepted,
            "images": self.images,
            "image_hits": self.image_hits,
            "image_tokens": self.image_tokens,
            "image_refusals": self.image_refusals,
            "image_encode": self.image_encode.snapshot(),
            "videos": self.videos,
            "video_tokens": self.video_tokens,
        }


def wants_prometheus(accept: str | None, query_format: str | None) -> bool:
    """True when the request asks for Prometheus text format via ?format=prometheus or Accept header."""
    if (query_format or "").lower() in ("prometheus", "prom", "openmetrics"):
        return True
    if not accept:
        return False
    best_prom, best_json = -1.0, -1.0
    for part in accept.split(","):
        items = [p.strip() for p in part.split(";") if p.strip()]
        if not items:
            continue
        mime = items[0].lower()
        q = 1.0
        for param in items[1:]:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        if q <= 0:
            continue
        if mime in ("text/plain", "application/openmetrics-text"):
            best_prom = max(best_prom, q)
        elif mime == "application/json":
            best_json = max(best_json, q)
    return best_prom > 0 and best_prom >= best_json


def _esc(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(pairs: list[tuple[str, str]]) -> str:
    if not pairs:
        return ""
    return "{" + ",".join(f'{k}="{_esc(v)}"' for k, v in pairs) + "}"


def _num(v: float | int) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "+Inf" if v > 0 else "-Inf"
    if v == 0:
        return "0"
    s = repr(float(v))
    return s[:-2] if s.endswith(".0") else s


class _Builder:
    """Collects samples by metric family so each # HELP / # TYPE is emitted exactly once."""

    def __init__(self):
        self._order: list[str] = []
        self._meta: dict[str, tuple[str, str]] = {}
        self._lines: dict[str, list[str]] = {}

    def add(self, name: str, kind: str, help_text: str, labels: list[tuple[str, str]], value: float | int) -> None:
        if name not in self._meta:
            self._order.append(name)
            self._meta[name] = (kind, help_text)
            self._lines[name] = []
        self._lines[name].append(f"{name}{_labels(labels)} {_num(value)}")

    def add_histogram(self, name: str, help_text: str, labels: list[tuple[str, str]],
                      snap: tuple[tuple[float, ...], list[int], float, int]) -> None:
        if name not in self._meta:
            self._order.append(name)
            self._meta[name] = ("histogram", help_text)
            self._lines[name] = []
        buckets, counts, total, count = snap
        for i, bound in enumerate(buckets):
            self._lines[name].append(f"{name}_bucket{_labels(labels + [('le', _num(bound))])} {counts[i]}")
        self._lines[name].append(f"{name}_bucket{_labels(labels + [('le', '+Inf')])} {counts[-1]}")
        self._lines[name].append(f"{name}_sum{_labels(labels)} {_num(total)}")
        self._lines[name].append(f"{name}_count{_labels(labels)} {count}")

    def render(self) -> str:
        out: list[str] = []
        for name in self._order:
            kind, help_text = self._meta[name]
            out.append(f"# HELP {name} {help_text}")
            out.append(f"# TYPE {name} {kind}")
            out.extend(self._lines[name])
        return "\n".join(out) + "\n"


def render_prometheus(entries: list[tuple[dict, dict]]) -> str:
    """Render one or more `(metrics_dict, prom_stats_snapshot)` pairs in Prometheus 0.0.4 text format."""
    b = _Builder()
    hw_emitted = False

    for m, p in entries:
        engine = m.get("engine") or {}
        live = m.get("live") or {}
        slots = live.get("slots") or {}
        totals = m.get("totals") or {}
        model = str(engine.get("model") or "default")
        ml = [("model_name", model)]

        # ---- requests and tokens: gauges and counters ----
        running = int(slots.get("active") or 0)
        waiting = int(live.get("queued") or 0)
        b.add("basalt_requests_running", "gauge", "Number of requests currently running.", ml, running)
        b.add("basalt_requests_waiting", "gauge", "Number of requests waiting to be processed.", ml, waiting)

        prompt_tok = int(totals.get("prompt") or 0)
        reused_tok = int(totals.get("reused") or 0)
        gen_tok = int(totals.get("written") or 0)
        b.add("basalt_prompt_tokens_total", "counter", "Number of prefill tokens processed.", ml, prompt_tok)
        b.add("basalt_generation_tokens_total", "counter", "Number of generation tokens processed.", ml, gen_tok)
        b.add("basalt_prefix_cache_hit_tokens_total", "counter", "Number of prefix cache hit tokens.", ml, reused_tok)
        b.add("basalt_prefix_cache_query_tokens_total", "counter", "Number of prefix cache queried tokens.", ml, prompt_tok)

        finished = p.get("finished") or {}
        for reason, count in sorted(finished.items()):
            b.add("basalt_requests_finished_total", "counter", "Count of finished requests by finish reason.",
                  ml + [("finished_reason", reason)], count)

        b.add("basalt_draft_tokens_total", "counter",
              "Total number of speculative draft tokens proposed.", ml, int(p.get("drafts_offered") or 0))
        b.add("basalt_draft_tokens_accepted_total", "counter",
              "Total number of speculative draft tokens accepted.", ml, int(p.get("drafts_accepted") or 0))

        # ---- latency histograms ----
        b.add_histogram("basalt_time_to_first_token_seconds", "Histogram of time to first token in seconds.", ml, p["ttft"])
        b.add_histogram("basalt_request_duration_seconds", "Histogram of end to end request latency in seconds.", ml, p["e2e"])
        b.add_histogram("basalt_time_per_output_token_seconds", "Histogram of time per output token in seconds.", ml, p["tpot"])

        # ---- image input ----
        if p.get("images") is not None:
            b.add("basalt_images_total", "counter", "Images that requests asked for, cache hits included.",
                  ml, int(p["images"]))
            b.add("basalt_image_cache_hits_total", "counter", "Images answered from the embedding cache.",
                  ml, int(p.get("image_hits") or 0))
            b.add("basalt_image_tokens_total", "counter", "Image tokens that requests put in their prompts.",
                  ml, int(p.get("image_tokens") or 0))
            b.add("basalt_image_refusals_total", "counter", "Pictures that did not arrive: read or encoded refused.",
                  ml, int(p.get("image_refusals") or 0))
            b.add("basalt_videos_total", "counter", "Videos that requests asked for, cache hits included.",
                  ml, int(p.get("videos") or 0))
            b.add("basalt_video_tokens_total", "counter", "Video tokens that requests put in their prompts.",
                  ml, int(p.get("video_tokens") or 0))
            snap_img = p.get("image_encode")
            if snap_img is not None:
                b.add_histogram("basalt_image_encode_seconds",
                                "Histogram of one request's image encode time in seconds, one sample per request that "
                                "encoded a picture.", ml, snap_img)

        # ---- Basalt-specific engine metrics ----
        cur_state = str(live.get("state") or "idle")
        for st in STATES:
            b.add("basalt_model_state", "gauge", "Current model state (1 for active state).",
                  ml + [("state", st)], 1 if cur_state == st else 0)
        b.add("basalt_decode_tokens_per_second", "gauge", "Current live decode throughput in tokens per second.",
              ml, float(live.get("tok_s") or 0.0))
        b.add("basalt_prefill_tokens_per_second", "gauge", "Current live prefill throughput in tokens per second.",
              ml, float(live.get("prefill_tok_s_mean") or 0.0))
        b.add("basalt_max_context_tokens", "gauge", "Configured maximum context length in tokens.",
              ml, int(engine.get("max_context") or 0))
        b.add("basalt_prompt_seconds_total", "counter", "Total time spent in prompt processing in seconds.",
              ml, float(totals.get("prompt_ms") or 0.0) / 1000.0)
        b.add("basalt_decode_seconds_total", "counter", "Total time spent in token generation in seconds.",
              ml, float(totals.get("decode_ms") or 0.0) / 1000.0)
        spill = engine.get("spill")
        spill_bytes = spill.get("bytes") if isinstance(spill, dict) else None
        if isinstance(spill, dict):
            spill = spill.get("experts")
        if spill is not None:
            b.add("basalt_experts_spilled", "gauge", "Number of routed experts spilled to disk.",
                  ml, int(spill))
        if spill_bytes is not None:
            b.add("basalt_experts_spilled_bytes", "gauge", "Bytes of routed experts spilled to disk.",
                  ml, int(spill_bytes))
        if engine.get("expert_total") is not None:
            b.add("basalt_experts", "gauge", "Total number of routed experts.",
                  ml, int(engine["expert_total"]))

        lookups = p.get("expert_lookups")
        if isinstance(lookups, dict):
            for tier in ("vram", "peer", "ram", "ssd"):
                if lookups.get(tier) is not None:
                    b.add("basalt_expert_lookups_total", "counter",
                          "Total routed expert lookups served by tier since the engine started.",
                          ml + [("tier", tier)], int(lookups[tier]))

        accept_pos = p.get("accept_pos")
        if accept_pos:
            for pos, (acc, off) in enumerate(accept_pos, start=1):
                pl = ml + [("position", str(pos))]
                b.add("basalt_draft_position_offered_total", "counter",
                      "Total speculative draft tokens proposed at each 1-based draft position since the engine started.",
                      pl, int(off))
                b.add("basalt_draft_position_accepted_total", "counter",
                      "Total speculative draft tokens accepted at each 1-based draft position since the engine started.",
                      pl, int(acc))

        conv = m.get("conversation") or {}
        if conv.get("parked") is not None:
            b.add("basalt_conversation_cache_parked", "gauge",
                  "Number of conversations currently parked in the conversation cache.", ml, int(conv["parked"]))
        if conv.get("bytes") is not None:
            b.add("basalt_conversation_cache_bytes", "gauge",
                  "Bytes currently held in the conversation cache.", ml, int(conv["bytes"]))
        if conv.get("evictions") is not None:
            b.add("basalt_conversation_cache_evictions_total", "counter",
                  "Conversations evicted from the conversation cache since the engine started.",
                  ml, int(conv["evictions"]))
        if conv.get("refused") is not None:
            b.add("basalt_conversation_parking_refused_total", "counter",
                  "Conversation-cache parkings refused by RAM admission since the engine started.",
                  ml, int(conv["refused"]))
        # The disk tier's own figures: a write or a read that went to disk is not the RAM tier's business, and a
        # counter that mixes the two cannot tell a tier that is working from one that is being refused.
        if conv.get("disk_files") is not None:
            b.add("basalt_conversation_disk_conversations", "gauge",
                  "Conversations of this model the disk tier keeps.", ml, int(conv["disk_files"]))
            b.add("basalt_conversation_disk_bytes", "gauge",
                  "Bytes of this model's conversation files on disk.", ml, int(conv["disk_bytes"]))
        if conv.get("disk_counted") is not None:
            b.add("basalt_conversation_disk_counted_bytes", "gauge",
                  "Bytes the disk tier's budget holds, every setting's files included.",
                  ml, int(conv["disk_counted"]))
        if conv.get("disk_budget") is not None:
            b.add("basalt_conversation_disk_budget_bytes", "gauge",
                  "The disk tier's byte budget (--conversation-cache-disk-mib).", ml, int(conv["disk_budget"]))
        if conv.get("disk_written") is not None:
            b.add("basalt_conversation_disk_writes_total", "counter",
                  "Conversations the disk tier wrote since the engine started.", ml, int(conv["disk_written"]))
        if conv.get("disk_written_bytes") is not None:
            b.add("basalt_conversation_disk_written_bytes_total", "counter",
                  "Bytes the disk tier's writes put in its folder since the engine started.",
                  ml, int(conv["disk_written_bytes"]))
        if conv.get("disk_whole_bytes") is not None:
            b.add("basalt_conversation_disk_whole_bytes_total", "counter",
                  "Bytes those conversations hold, the shared files they reuse counted in full.",
                  ml, int(conv["disk_whole_bytes"]))
        if conv.get("disk_read_bytes") is not None:
            b.add("basalt_conversation_disk_read_bytes_total", "counter",
                  "Bytes read back from the disk tier since the engine started.", ml, int(conv["disk_read_bytes"]))
        if conv.get("disk_restored") is not None:
            b.add("basalt_conversation_disk_restores_total", "counter",
                  "Conversations the disk tier read back since the engine started.", ml, int(conv["disk_restored"]))
        if conv.get("disk_evicted") is not None:
            b.add("basalt_conversation_disk_evictions_total", "counter",
                  "Conversations the disk tier evicted for its budget since the engine started.",
                  ml, int(conv["disk_evicted"]))
        if conv.get("disk_dropped") is not None:
            b.add("basalt_conversation_disk_dropped_total", "counter",
                  "Conversation files the disk tier dropped since the engine started.", ml, int(conv["disk_dropped"]))
        if conv.get("disk_streamed") is not None:
            b.add("basalt_conversation_disk_streamed_writes_total", "counter",
                  "Of the disk tier's writes, those written a piece at a time from the session, with no image of the "
                  "conversation in RAM.", ml, int(conv["disk_streamed"]))
        if conv.get("disk_streamed_bytes") is not None:
            b.add("basalt_conversation_disk_streamed_written_bytes_total", "counter",
                  "Bytes those streamed writes put in the disk tier's folder.", ml, int(conv["disk_streamed_bytes"]))
        if conv.get("disk_kv_in_files") is not None:
            b.add("basalt_conversation_disk_kv_in_files_reads_total", "counter",
                  "Of the disk tier's reads, those whose K/V stayed in its files until the model took it.",
                  ml, int(conv["disk_kv_in_files"]))
        for gate in ("budget", "volume", "queue"):
            if conv.get("disk_refused_" + gate) is not None:
                b.add("basalt_conversation_disk_refusals_total", "counter",
                      "Times a disk-tier gate refused a write before it began, by gate: the budget, the volume's free "
                      "space, or the write queue.", ml + [("gate", gate)], int(conv["disk_refused_" + gate]))
        ct = p.get("conversation_totals")
        if isinstance(ct, dict):
            b.add("basalt_conversation_cache_restores_total", "counter",
                  "Conversation-cache restores since the engine started.", ml, int(ct.get("restores") or 0))
            b.add("basalt_conversation_cache_restored_tokens_total", "counter",
                  "Total tokens restored from the conversation cache since the engine started.",
                  ml, int(ct.get("restored_tokens") or 0))
            b.add("basalt_conversation_cache_restore_seconds_total", "counter",
                  "Total time spent restoring from the conversation cache in seconds since the engine started.",
                  ml, float(ct.get("restored_ms") or 0.0) / 1000.0)

        gaps = m.get("gaps")
        if isinstance(gaps, dict):
            for cause, count in (gaps.get("counts") or {}).items():
                b.add("basalt_decode_gaps_over_bar_total", "counter",
                      "Decode gaps over the bar by cause since the engine started.", ml + [("cause", str(cause))],
                      int(count))
            for slot, gap in (gaps.get("slots") or {}).items():
                b.add("basalt_decode_gap_last_ms", "gauge", "The slot's last decode gap in milliseconds.",
                      ml + [("slot", str(slot))], float(gap))
            b.add("basalt_decode_gap_max_ms", "gauge",
                  "The largest decode gap over the bar since the engine started, in milliseconds.",
                  ml, float(gaps.get("gap_max_ms") or 0.0))
            b.add("basalt_engine_decode_busy_seconds_total", "counter",
                  "Engine time inside the model's decode calls, in seconds: the decode windows only (no prompt reads, "
                  "no first window of a request, no waits or writes). With basalt_engine_decode_tokens_total it gives "
                  "the decode rate of the windows.",
                  ml, float(gaps.get("decode_busy_s") or 0.0))
            b.add("basalt_engine_decode_tokens_total", "counter",
                  "Tokens from the windows counted in basalt_engine_decode_busy_seconds_total.",
                  ml, int(gaps.get("decode_tokens") or 0))

        # ---- Per-model GPU memory breakdown and expert slots ----
        hw = m.get("hardware") or {}
        hw_static_gpus = (m.get("hardware_static") or {}).get("gpus") or []
        for i, g in enumerate(hw.get("gpus") or []):
            gname = g.get("name") or (hw_static_gpus[i].get("name") if i < len(hw_static_gpus) else None) or f"gpu{i}"
            mgl = ml + [("gpu", str(i)), ("name", str(gname))]
            if g.get("expert_slots") is not None:
                b.add("basalt_gpu_expert_slots", "gauge",
                      "Number of routed expert slots currently held on the GPU.", mgl, int(g["expert_slots"]))
            vp = g.get("vram_parts")
            if isinstance(vp, dict):
                for part in ("experts", "kv", "other"):
                    if vp.get(part) is not None:
                        b.add("basalt_gpu_memory_part_bytes", "gauge",
                              "GPU memory breakdown in bytes by part.", mgl + [("part", part)], int(vp[part]))

        # ---- Host / GPU hardware metrics (emitted once per scrape) ----
        if not hw_emitted:
            for i, g in enumerate(hw.get("gpus") or []):
                gname = g.get("name") or (hw_static_gpus[i].get("name") if i < len(hw_static_gpus) else None) or f"gpu{i}"
                gl = [("gpu", str(i)), ("name", str(gname))]
                if g.get("mem_used") is not None:
                    b.add("basalt_gpu_memory_used_bytes", "gauge", "GPU memory used in bytes.", gl, int(g["mem_used"]))
                if g.get("mem_total") is not None:
                    b.add("basalt_gpu_memory_total_bytes", "gauge", "GPU memory total in bytes.", gl, int(g["mem_total"]))
                if g.get("util") is not None:
                    b.add("basalt_gpu_utilization_ratio", "gauge", "GPU utilization ratio (0 to 1).",
                          gl, float(g["util"]) / 100.0)
                if g.get("temp") is not None:
                    b.add("basalt_gpu_temperature_celsius", "gauge", "GPU temperature in Celsius.", gl, float(g["temp"]))
                if g.get("power") is not None:
                    b.add("basalt_gpu_power_watts", "gauge", "GPU power draw in Watts.", gl, float(g["power"]))
            if hw.get("ram_used") is not None:
                b.add("basalt_ram_used_bytes", "gauge", "Host RAM used in bytes.", [], int(hw["ram_used"]))
            if hw.get("ram_total") is not None:
                b.add("basalt_ram_total_bytes", "gauge", "Host RAM total in bytes.", [], int(hw["ram_total"]))
            hw_emitted = True

    # Host RAM breakdown (emitted once per scrape, preferring a loaded model's ram_parts)
    ram_parts = None
    for m, _ in entries:
        rp = (m.get("hardware") or {}).get("ram_parts")
        if isinstance(rp, dict):
            if ram_parts is None or (rp.get("experts") or 0) > (ram_parts.get("experts") or 0):
                ram_parts = rp
    if isinstance(ram_parts, dict):
        for part in ("experts", "page_cache", "other"):
            if ram_parts.get(part) is not None:
                b.add("basalt_ram_part_bytes", "gauge",
                      "Host RAM breakdown in bytes by part.", [("part", part)], int(ram_parts[part]))

    return b.render()
