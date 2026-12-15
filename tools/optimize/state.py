"""Crash-safe JSONL trial ledger and resume state for basalt-optimize."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


class TrialLedger:
    """Append-only JSONL ledger that records PENDING before execution and RESULT after."""

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.out_dir / "trials.jsonl"
        self._trials: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.ledger_path.is_file():
            return
        pending: dict[str, dict[str, Any]] = {}
        for line in self.ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_type = ev.get("event")
            key = str(ev.get("config_key", ""))
            if not key:
                continue
            if event_type == "PENDING":
                pending[key] = ev
            elif event_type == "RESULT":
                pending.pop(key, None)
                self._trials[key] = ev

        for key, ev in pending.items():
            self._trials[key] = {
                "event": "RESULT",
                "trial_id": ev.get("trial_id", ""),
                "config_key": key,
                "config": ev.get("config", {}),
                "status": "CRASHED_PREV",
                "tg_tps": 0.0,
                "pp_tps": 0.0,
                "error": "previous run did not complete (crash/reboot/kill)",
                "ts": ev.get("ts", 0.0),
            }

    def _append(self, payload: dict[str, Any]) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def record_pending(self, trial_id: str, config_key: str, config: dict[str, Any]) -> None:
        self._append(
            {
                "event": "PENDING",
                "trial_id": trial_id,
                "config_key": config_key,
                "config": config,
                "ts": time.time(),
            }
        )

    def record_result(self, result: dict[str, Any]) -> None:
        payload = {"event": "RESULT", "ts": time.time(), **result}
        self._append(payload)
        self._trials[str(result["config_key"])] = payload

    def get(self, config_key: str) -> dict[str, Any] | None:
        return self._trials.get(config_key)

    def all_results(self) -> list[dict[str, Any]]:
        return list(self._trials.values())

    def save_json(self, name: str, data: Any) -> Path:
        p = self.out_dir / name
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return p
