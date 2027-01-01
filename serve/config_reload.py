"""Watch --config and apply changes safely without restarting the server."""
from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

from serve.config import (
    check_engine_flags, check_engine_values, engine_groups, model_settings, more_samplers_on, read_config,
    sampling_defaults_from_config, settings_view, unfiltered_penalty,
)
from serve.config_check import raising_parser
from serve.config_diff import (
    ConfigSnapshot, ModelSnapshot, ReplicaSpec, apply_live_to_service, apply_replica_spec, build_replica_spec,
    classify_changes, close_vision_safe, engine_fingerprint, live_field_labels, live_settings, make_vision,
    merge_live, norm_path, server_restart_dict,
)
from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy
from serve.engine.vision import flag_refused
from serve.start_checks import check_start, model_file_problems, pack_model
from serve.util.console import tagged

POLL_S = 0.5
DEBOUNCE_S = 0.3
READ_RETRY_LIMIT = 4


def _acquire_all_fifos(replicas) -> tuple[bool, list]:
    """Non-blocking acquire of fifo and batch ctl for every replica; releases all on any busy replica."""
    held = []
    for r in replicas:
        if not r.fifo.acquire(blocking=False):
            _release_all_fifos(held)
            return False, []
        ctl = getattr(r.engine, "ctl", None) if getattr(r.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(blocking=False):
            r.fifo.release()
            _release_all_fifos(held)
            return False, []
        with r.status_lock:
            busy = bool(r.live_reqs or r.status.get("busy") or r.status.get("queued"))
        if busy:
            if ctl is not None:
                ctl.release()
            r.fifo.release()
            _release_all_fifos(held)
            return False, []
        held.append((r, ctl))
    return True, held


def _release_all_fifos(held: list) -> None:
    for r, ctl in reversed(held):
        if ctl is not None:
            ctl.release()
        r.fifo.release()


class ConfigReloader:
    """Watches the --config file and applies Kind 1 (live), Kind 2 (at idle) and Kind 3 (restart-reported) changes."""

    def __init__(self, path: str, cli: list[str], router, *, engine_bin: str | None = None, known=None,
                 initial_text: str, initial_checked: list[tuple], initial_cfgs: list[dict | None],
                 initial_replica_cfgs: dict[str, list[dict]], poll_s: float = POLL_S, debounce_s: float = DEBOUNCE_S,
                 shared=None, initial_bytes: bytes | None = None):
        self.path = os.path.abspath(path)
        self.cli = list(cli)
        self.router = router
        self.shared = shared if shared is not None else getattr(router, "shared", None)
        self.engine_bin = engine_bin
        self.known = known
        self.poll_s = poll_s
        self.debounce_s = debounce_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        self._pack_sampling: dict[str, dict] = {}
        self._services: dict[str, object] = {}
        self._name_by_path: dict[str, str] = {}
        self._verified: dict[str, tuple[tuple, list[ReplicaSpec], list]] = {}
        multi = len(router.services) > 1
        models: list[ModelSnapshot] = []
        for (a, _, file_engine, cli_engine), cfg in zip(initial_checked, initial_cfgs, strict=True):
            if cfg is None:
                continue
            name = cfg.get("model_name") or a.alias or (Path(a.model).name if a.model else "basalt")
            svc = next((s for s in router.services if s.model == name), None)
            if svc is None:
                continue
            pack_sampling = {} if a.mock_engine else sampling_defaults_from_config(cfg)
            self._pack_sampling[name] = pack_sampling
            self._services[name] = svc
            norm_p = norm_path(a.model)
            if not a.alias and norm_p:
                self._name_by_path[norm_p] = name
            rcfgs = initial_replica_cfgs.get(name) or [cfg]
            fp = engine_fingerprint(a, file_engine, cli_engine)
            rspec = [build_replica_spec(a, rc, svc, known, multi or len(rcfgs) > 1, fp) for rc in rcfgs]
            self._verified[name] = (fp, rspec, [r.vision for r in router.replicas_for(svc)])
            models.append(ModelSnapshot(
                name=name, model_path=norm_p,
                adapter_aliases=tuple(e.alias for e, _ in getattr(a, "adapters", ())),
                replica_count=len(router.replicas_for(svc)),
                live=live_settings(a, svc, pack_sampling), engine_fingerprint=fp, replicas=rspec,
            ))
        self._current = ConfigSnapshot(server=server_restart_dict(initial_checked[0][0]), models=models)
        # Anchor the baseline to the exact content parsed at startup and force the first poll to check disk,
        # so edits written while startup checks were running are never missed.
        self._last_hash = self._hash_bytes(initial_bytes if initial_bytes is not None else initial_text.encode("utf-8"))
        self._last_stat = None
        self._last_raw = self._safe_raw(initial_text)
        self._pending_hash: str | None = None
        self._pending_since = 0.0
        self._read_failures = 0
        self._read_error: str | None = None

        self._waiting: dict[str, tuple[ModelSnapshot, tuple[dict, dict] | None, str]] = {}
        self._restart_fields: list[str] = []
        self._error: str | None = None
        self._failed_hash: str | None = None
        self._last_applied_raw = self._last_raw

    @staticmethod
    def _hash_bytes(raw: bytes) -> str:
        return hashlib.sha256(raw).hexdigest()

    def _safe_raw(self, text: str):
        try:
            return read_config(self.path, text=text)
        except ValueError:
            return None

    def _stat(self):
        try:
            st = os.stat(self.path)
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        print(tagged("config", f"watching {os.path.basename(self.path)} for changes"), flush=True)
        self._thread = threading.Thread(target=self._run, daemon=True, name="config-reload")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=5)

    def pending_config(self) -> dict | None:
        """Status for /metrics and the stats page; None when nothing is pending, waiting or errored."""
        with self._lock:
            restart, waiting = list(self._restart_fields), list(self._waiting)
            error = self._read_error or self._error
        if not restart and not waiting and not error:
            return None
        return {"restart_required": bool(restart), "restart_fields": restart, "waiting_models": waiting, "error": error}

    def status_key(self) -> tuple:
        with self._lock:
            return (tuple(self._restart_fields), tuple(self._waiting), self._read_error or self._error)

    def needs_restart(self) -> bool:
        with self._lock:
            return bool(self._restart_fields or self._waiting or self._read_error or self._error)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception as e:  # noqa: BLE001 - watcher must never kill the server
                print(tagged("warning", f"config reload watcher error ({e})"), flush=True)
            self._stop.wait(self.poll_s)

    def poll_once(self) -> None:
        """One watcher tick: detect stabilized edits, parse & classify, and drain pending Kind-2 models."""
        self._check_file()
        # Hold off queued Kind-2 reloads while a newer disk change is still debouncing, so reverted edits do not unload.
        if not self._read_failures and self._pending_hash is None:
            self._drain_waiting()

    def _read_failed(self) -> None:
        self._read_failures += 1
        if self._read_failures == READ_RETRY_LIMIT:
            with self._lock:
                self._read_error = f"cannot read {os.path.basename(self.path)}"
            print(tagged("warning", f"config reload ignored (cannot read {self.path}); keeping running settings"), flush=True)

    def _check_file(self) -> None:
        st = self._stat()
        if st is None:
            self._read_failed()
            return
        if not self._read_failures and st == self._last_stat and self._pending_hash is None:
            return
        try:
            raw_bytes = Path(self.path).read_bytes()
        except OSError:
            self._read_failed()
            return
        if self._read_failures:
            self._read_failures = 0
            with self._lock:
                self._read_error = None   # the same bytes may still have a validation or engine error
        digest = self._hash_bytes(raw_bytes)
        if digest == self._last_hash:
            self._last_stat = st
            self._pending_hash = None
            return
        now = time.monotonic()
        if digest != self._pending_hash:
            self._pending_hash = digest
            self._pending_since = now
            return
        if now - self._pending_since < self.debounce_s:
            return
        self._pending_hash = None
        self._last_stat = st
        self._last_hash = digest
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            msg = f"not valid UTF-8: {e.reason}"
            self._record_error(msg)
            print(tagged("warning", f"config reload ignored ({msg}); keeping running settings"), flush=True)
            return
        self._process_text(text, digest)

    def _record_error(self, message: str | None) -> None:
        with self._lock:
            self._error = message

    def _sync_views(self, raw: dict | None) -> None:
        """Keep ConfigText and settings_view aligned with what is now active."""
        if self.shared is None or raw is None or self.needs_restart():
            return
        ct = getattr(self.shared, "config_text", None)
        if ct is not None and hasattr(ct, "mark_applied"):
            ct.mark_applied(raw)
        try:
            self.shared.settings_view = settings_view(self.path, self.cli)
        except ValueError:
            pass

    def _validate_and_parse(self, text: str) -> tuple[dict, ConfigSnapshot]:
        """Run startup checks against `text` and return (raw_dict, candidate_snapshot)."""
        from serve.server import ModelError, check_model, check_models, co_resident_refusal, plan_of, replica_configs

        raw = read_config(self.path, text=text)
        eb = self.engine_bin
        refused = (lambda path, group, _eb=eb: flag_refused(_eb, path, group)) if eb else None
        checked = model_settings(raising_parser(), self.cli, refused, text=text)
        file_probs = model_file_problems(checked)
        if file_probs:
            raise ValueError(file_probs[0])
        check_start(checked)
        for m, _, file_engine, cli_engine in checked:
            if pack_model(m):
                check_engine_flags(file_engine, self.known, f"--config {os.path.basename(self.path)}")
            for group in engine_groups(file_engine + cli_engine):
                check_engine_values(group, f"--config {os.path.basename(self.path)}")

        cur_by_name = {m.name: m for m in self._current.models}
        multi = len(checked) > 1
        cand_models: list[ModelSnapshot] = []
        for m, used, file_engine, cli_engine in checked:
            norm_p = norm_path(m.model)
            name = m.alias or self._name_by_path.get(norm_p) or (Path(m.model).name if m.model else "basalt")
            svc = self._services.get(name)
            pack_sampling = self._pack_sampling.get(name, {})
            eff_more = m.more_samplers == "on" and (m.mock_engine or (self.known is not None and "--more-samplers" in self.known))
            sampling = {**pack_sampling, **m.sampling_launch}
            if not eff_more and more_samplers_on(sampling):
                raise ValueError("--more-samplers is off: a default that sets "
                                 + ", ".join(more_samplers_on(sampling)) + " needs --more-samplers on")
            for entry, own in getattr(m, "adapters", ()):
                asamp = {**pack_sampling, **own.sampling_launch}
                if not eff_more and more_samplers_on(asamp):
                    raise ValueError(f"{entry.alias}: a default that sets {', '.join(more_samplers_on(asamp))} needs --more-samplers on")

            fp = engine_fingerprint(m, file_engine, cli_engine)
            cur = cur_by_name.get(name)
            replicas = None
            replica_count = cur.replica_count if cur is not None else (
                len(m.max_running_cards) if getattr(m, "max_running_cards", None) else 1
            )
            if svc is not None and cur is not None and cur.model_path == norm_p:
                if fp != cur.engine_fingerprint:
                    plan = plan_of(m, file_engine, cli_engine)
                    try:
                        cfg = check_model(m, file_engine, cli_engine, used, self.known, plan)
                    except ModelError as e:
                        raise ValueError(str(e)) from None
                    rcfgs = replica_configs(cfg)
                    replica_count = len(rcfgs)
                    replicas = [build_replica_spec(m, rc, svc, self.known, multi or len(rcfgs) > 1, fp) for rc in rcfgs]
                else:
                    replicas = cur.replicas
            live = live_settings(m, svc, pack_sampling) if svc is not None else None
            cand_models.append(ModelSnapshot(
                name=name, model_path=norm_p,
                adapter_aliases=tuple(e.alias for e, _ in getattr(m, "adapters", ())),
                replica_count=replica_count,
                live=live if live is not None else (cur.live if cur is not None else self._current.models[0].live),
                engine_fingerprint=fp, replicas=replicas,
            ))

        if self.router.max_loaded > 1:
            cards_map = {}
            for m in cand_models:
                if m.replicas:
                    cards_map[m.name] = frozenset(
                        i for r in m.replicas for i in [*r.gpu_indices, *([r.vision_card] if r.vision_card is not None else [])]
                    )
                elif m.name in self._services:
                    cards_map[m.name] = self.router.cards(self._services[m.name])
            refusal = co_resident_refusal(self.router.max_loaded, cards_map)
            if refusal:
                raise ValueError(refusal)
        check_models(list(self.router.services), dict(self.router.pools))
        return raw, ConfigSnapshot(server=server_restart_dict(checked[0][0]), models=cand_models)

    def _process_text(self, text: str, digest: str) -> None:
        if digest == self._failed_hash:
            return
        try:
            raw, candidate = self._validate_and_parse(text)
        except Exception as e:
            msg = str(e)
            self._record_error(msg)
            print(tagged("warning", f"config reload ignored ({msg}); keeping running settings"), flush=True)
            return

        with self._lock:
            self._error = None
            self._failed_hash = None
        diff = classify_changes(self._current, candidate)
        prev_raw = self._last_raw
        self._last_raw = raw

        if not diff.any():
            with self._lock:
                self._restart_fields = []
                self._waiting.clear()
            if raw != prev_raw:
                print(tagged("config", "file changed, effective settings unchanged (command-line flags take precedence)"),
                      flush=True)
            self._last_applied_raw = raw
            self._sync_views(raw)
            return

        with self._lock:
            prev_restart = list(self._restart_fields)
            self._restart_fields = list(diff.restart_fields)
        if diff.restart_fields and diff.restart_fields != prev_restart:
            print(tagged("config", f"server settings changed ({', '.join(diff.restart_fields)}); restart to apply"),
                  flush=True)

        cur_by_name = {m.name: m for m in self._current.models}
        deferred_live: dict[str, tuple[dict, dict]] = {}
        for name, (cand_m, changed_live, changed_adapted) in diff.live_models.items():
            svc = self._services[name]
            imm_live, imm_adapted = changed_live, changed_adapted
            if "sampling_defaults" in changed_live or any("sampling_defaults" in d for d in changed_adapted.values()):
                cur_more = bool(getattr(svc, "more_samplers", False))
                cand_more = bool(cand_m.replicas[0].more_samplers) if cand_m.replicas else cur_more
                if cand_more != cur_more:
                    def_live = {"sampling_defaults": changed_live["sampling_defaults"]} if "sampling_defaults" in changed_live else {}
                    def_adapted = {a: {"sampling_defaults": d["sampling_defaults"]}
                                   for a, d in changed_adapted.items() if "sampling_defaults" in d}
                    if name in diff.engine_models:
                        deferred_live[name] = (def_live, def_adapted)
                    imm_live = {k: v for k, v in changed_live.items() if k != "sampling_defaults"}
                    imm_adapted = {a: rest for a, d in changed_adapted.items()
                                   if (rest := {k: v for k, v in d.items() if k != "sampling_defaults"})}
            if not imm_live and not imm_adapted:
                continue
            if "sampling_defaults" in imm_live and unfiltered_penalty(imm_live["sampling_defaults"]):
                print(tagged("warning", f"{name} repetition penalty without a tail filter can degrade "
                             "sampled text. Try --top-p 0.95 or --top-k 40."), flush=True)
            apply_live_to_service(self.router, svc, imm_live, imm_adapted)
            cur_by_name[name].live = merge_live(cur_by_name[name].live, imm_live, imm_adapted)
            print(tagged("config", f"applied live changes for {name} ({', '.join(live_field_labels(imm_live, imm_adapted))})"),
                  flush=True)

        with self._lock:
            for name in list(self._waiting):
                if name not in diff.engine_models:
                    self._waiting.pop(name, None)
            for name, cand_m in diff.engine_models.items():
                already = name in self._waiting
                self._waiting[name] = (cand_m, deferred_live.get(name), digest)
                if not already:
                    print(tagged("config", f"{name} engine changes queued, waiting for idle"), flush=True)
        self._last_applied_raw = raw
        self._sync_views(raw)

    def _drain_waiting(self) -> None:
        """Apply queued Kind-2 engine changes one model at a time as each becomes idle."""
        with self._lock:
            pending = list(self._waiting.items())
        for name, (cand_m, deferred, digest) in pending:
            if self._stop.is_set():
                return
            if digest != self._last_hash:   # a newer edit failed to parse or validate
                continue
            outcome = self._try_apply_kind2(name, cand_m, deferred, digest)
            if outcome == "applied":
                with self._lock:
                    cur_entry = self._waiting.get(name)
                    if cur_entry is not None and cur_entry[2] == digest:
                        self._waiting.pop(name, None)
                    if self._error and self._error.startswith(f"{name}: ") and self._failed_hash != digest:
                        self._error = None
                        self._failed_hash = None
                    for m in self._current.models:
                        if m.name == name:
                            m.engine_fingerprint = cand_m.engine_fingerprint
                            m.replicas = cand_m.replicas
                            if deferred is not None:
                                m.live = merge_live(m.live, deferred[0], deferred[1])
                            break
                self._sync_views(self._last_applied_raw)
            elif outcome == "failed":
                with self._lock:
                    cur_entry = self._waiting.get(name)
                    if cur_entry is not None and cur_entry[2] == digest:
                        self._waiting.pop(name, None)
                    self._failed_hash = digest
                self._sync_views(self._last_applied_raw)

    def _try_apply_kind2(self, name: str, cand_m: ModelSnapshot, deferred: tuple[dict, dict] | None, digest: str) -> str:
        """Attempt to swap `name` to `cand_m.replicas` if idle. Returns 'busy', 'applied', or 'failed'."""
        svc = self._services[name]
        replicas = list(self.router.replicas_for(svc))
        new_specs = cand_m.replicas
        cur_m = next(m for m in self._current.models if m.name == name)
        verified_fp, old_specs, verified_visions = self._verified.get(name, (cur_m.engine_fingerprint, cur_m.replicas, None))
        if not new_specs or not old_specs or len(new_specs) != len(replicas) or len(old_specs) != len(replicas):
            return "failed"

        with self.router.cv:
            if (self.router.stopping or self.router.paused or self.router._sleep_control
                    or svc in self.router.slept or self.router.swap is not None
                    or self.router._unloading is not None or self.router.busy[svc] > 0
                    or any(t.svc is svc for t in self.router.queue)):
                return "busy"
            if any(getattr(r, "external_sleep", False) for r in replicas):
                return "busy"
            self.router._unloading = svc
            was_active = svc in self.router.active

        release_needed = True
        try:
            was_parked = False
            if self.router.cache is not None:
                with self.router.park_lock:
                    self.router.prune()
                    for r in replicas:
                        if r in self.router.cache:
                            was_parked = True
                            self.router._evict(r, "config changed")

            ok, held = _acquire_all_fifos(replicas)
            if not ok:
                return "busy"

            had_unverified = any(getattr(r, "_reload_rollback", None) is not None for r in replicas)
            intermediate_visions = [r.vision for r in replicas] if had_unverified else []
            old_visions = list(verified_visions) if (had_unverified and verified_visions) else [r.vision for r in replicas]
            old_live = cur_m.live
            was_loaded_awake = any(r.loaded() and getattr(r.engine, "asleep", False) is not True for r in replicas)
            has_disk = any(s.has_disk_cache for s in old_specs)
            new_visions: list = []
            try:
                for r in replicas:
                    r._reload_rollback = None
                    r._on_reload_ok = None
                for iv in intermediate_visions:
                    if iv not in old_visions:
                        close_vision_safe(iv)
                if was_parked:
                    print(tagged("config", f"updated parked {name} engine settings without waking it"), flush=True)
                elif was_loaded_awake:
                    note = ("conversations held only in RAM are lost; disk-cached ones survive" if has_disk
                            else "in-memory conversations will be lost")
                    print(tagged("config", f"reloading {name} with updated engine settings ({note})"), flush=True)
                else:
                    print(tagged("config", f"updated unloaded {name} engine settings"), flush=True)

                for r in replicas:
                    if r.loaded():
                        if getattr(r.engine, "asleep", False) is True and hasattr(r.engine, "discard"):
                            r.engine.discard()
                        elif hasattr(r.engine, "unload"):
                            r.engine.unload()
                    if r.vision is not None and hasattr(r.vision, "unload"):
                        r.vision.unload()

                new_visions = [make_vision(spec, r.engine) for r, spec in zip(replicas, new_specs, strict=True)]
                for r, spec, nv in zip(replicas, new_specs, new_visions, strict=True):
                    apply_replica_spec(r, spec, new_vision=nv)
                if deferred is not None:
                    apply_live_to_service(self.router, svc, deferred[0], deferred[1])
            except Exception:
                for nv in new_visions:
                    close_vision_safe(nv)
                for r, ospec, ov in zip(replicas, old_specs, old_visions, strict=True):
                    apply_replica_spec(r, ospec, new_vision=ov)
                raise
            finally:
                _release_all_fifos(held)

            new_cards = frozenset(
                i for s in new_specs for i in [*s.gpu_indices, *([s.vision_card] if s.vision_card is not None else [])]
            )
            with self.router.cv:
                card_conflict = self.router.multi and any(
                    other is not svc and (self.router.cards(other) & new_cards) for other in self.router.active
                )

            if not was_loaded_awake or card_conflict:
                self._arm_lazy_rollback(name, svc, replicas, verified_fp, old_specs, old_visions, new_visions,
                                        cand_m.engine_fingerprint, new_specs, old_live, deferred, digest)
                with self.router.cv:
                    if self.router.multi or svc in self.router.pools:
                        self.router.active.pop(svc, None)
                    self.router._unloading = None
                    self.router.cv.notify_all()
                release_needed = False
                return "applied"

            load_err = self._load_replicas(replicas)
            if load_err is None:
                for ov, nv in zip(old_visions, new_visions, strict=True):
                    if ov is not nv:
                        close_vision_safe(ov)
                self._verified[name] = (cand_m.engine_fingerprint, new_specs, new_visions)
                with self.router.cv:
                    self.router.errors.pop(id(svc), None)
                    if was_active or self.router.multi or svc in self.router.pools:
                        self.router.active[svc] = None
                    self.router._unloading = None
                    self.router.cv.notify_all()
                release_needed = False
                return "applied"

            err_text = str(load_err)
            print(tagged("error", f"config reload for {name} failed ({err_text}); rolled back to previous settings"),
                  flush=True)
            self._record_error(f"{name}: {err_text}")
            with self.router.cv:
                self.router.errors[id(svc)] = f"config reload failed: {err_text}"
            self._rollback_replicas(svc, replicas, old_specs, old_visions, new_visions, old_live, deferred)
            rb_err = self._load_replicas(replicas)
            with self.router.cv:
                if rb_err is None:
                    if was_active or self.router.multi or svc in self.router.pools:
                        self.router.active[svc] = None
                else:
                    print(tagged("error", f"rollback load for {name} also failed ({rb_err})"), flush=True)
                    if self.router.multi or svc in self.router.pools:
                        self.router.active.pop(svc, None)
                self.router._unloading = None
                self.router.cv.notify_all()
            release_needed = False
            return "failed"
        finally:
            if release_needed:
                with self.router.cv:
                    if self.router._unloading is svc:
                        self.router._unloading = None
                        self.router.cv.notify_all()

    @staticmethod
    def _load_replicas(replicas) -> Exception | None:
        loaded = []
        try:
            for r in replicas:
                prev_tries = getattr(r, "start_tries", None)
                if hasattr(r.engine, "RESTART_RETRY_S"):
                    r.start_tries = 1
                try:
                    r.load()
                finally:
                    r.start_tries = prev_tries
                loaded.append(r)
            return None
        except (EngineDied, EngineStartError, EngineStuck, GpuBusy, RuntimeError, ValueError, OSError) as e:
            for r in loaded:
                try:
                    r.swap_out()
                except Exception as cleanup_err:
                    print(tagged("warning", f"cleanup after failed reload failed ({cleanup_err})"), flush=True)
            return e

    def _rollback_replicas(self, svc, replicas, old_specs, old_visions, new_visions, old_live, deferred) -> None:
        for r, ospec, ov, nv in zip(replicas, old_specs, old_visions, new_visions, strict=True):
            with r.fifo:
                if r.loaded() and hasattr(r.engine, "unload"):
                    try:
                        r.engine.unload()
                    except Exception as cleanup_err:
                        print(tagged("warning", f"unload during rollback failed ({cleanup_err})"), flush=True)
                if nv is not ov:
                    close_vision_safe(nv)
                apply_replica_spec(r, ospec, new_vision=ov)
        if deferred is not None:
            restore = {k: getattr(old_live, k) for k in deferred[0]}
            restore_adapted = {alias: {k: old_live.adapted[alias][k] for k in diff if k in old_live.adapted.get(alias, {})}
                               for alias, diff in deferred[1].items()}
            apply_live_to_service(self.router, svc, restore, restore_adapted)

    def _arm_lazy_rollback(self, name: str, svc, replicas, old_fp: tuple, old_specs, old_visions, new_visions,
                           new_fp: tuple, new_specs, old_live, deferred, digest: str) -> None:
        """Install one-shot rollback/cleanup callbacks for a model whose new config will load lazily."""
        state = {"done": False, "loaded": 0}
        gate = threading.Lock()

        def clear_hooks():
            for r in replicas:
                r._reload_rollback = None
                r._on_reload_ok = None

        def on_ok():
            with gate:
                if state["done"]:
                    return
                state["loaded"] += 1
                if state["loaded"] < len(replicas):
                    return
                state["done"] = True
                clear_hooks()
            self._verified[name] = (new_fp, new_specs, new_visions)
            with self._lock:
                if self._error and self._error.startswith(f"{name}: "):
                    self._error = None
            with self.router.cv:
                self.router.errors.pop(id(svc), None)
            for ov, nv in zip(old_visions, new_visions, strict=True):
                if ov is not nv:
                    close_vision_safe(ov)

        def on_fail(exc: Exception, failed_replica) -> bool:
            with gate:
                if state["done"]:
                    return False
                state["done"] = True
                clear_hooks()
            err_text = str(exc)
            print(tagged("error", f"config reload for {name} failed ({err_text}); rolled back to previous settings"),
                  flush=True)
            restore = {k: getattr(old_live, k) for k in deferred[0]} if deferred is not None else {}
            restore_adapted = ({alias: {k: old_live.adapted[alias][k] for k in diff if k in old_live.adapted.get(alias, {})}
                                for alias, diff in deferred[1].items()} if deferred is not None else {})
            with self._lock:
                self._error = f"{name}: {err_text}"
                self._failed_hash = digest
                for m in self._current.models:
                    if m.name == name:
                        m.replicas = old_specs
                        m.engine_fingerprint = old_fp
                        if deferred is not None:
                            m.live = merge_live(m.live, restore, restore_adapted)
                        break
            with self.router.cv:
                self.router.errors[id(svc)] = f"config reload failed: {err_text}"
            for r, ospec, ov, nv in zip(replicas, old_specs, old_visions, new_visions, strict=True):
                if r is failed_replica:
                    if nv is not ov:
                        close_vision_safe(nv)
                    apply_replica_spec(r, ospec, new_vision=ov)
                else:
                    with r.fifo:
                        if r.loaded() and hasattr(r.engine, "unload"):
                            try:
                                r.engine.unload()
                            except Exception as cleanup_err:
                                print(tagged("warning", f"unload during lazy rollback failed ({cleanup_err})"), flush=True)
                        if nv is not ov:
                            close_vision_safe(nv)
                        apply_replica_spec(r, ospec, new_vision=ov)
            if deferred is not None:
                apply_live_to_service(self.router, svc, restore, restore_adapted)
            return True

        for r in replicas:
            r._reload_rollback = lambda exc, rep=r: on_fail(exc, rep)
            r._on_reload_ok = on_ok


def read_initial_config(path: str | None) -> tuple[bytes | None, str | None]:
    """Read and UTF-8-decode the initial --config file once so startup and the watcher share the same bytes."""
    if not path:
        return None, None
    try:
        raw = Path(path).read_bytes()
        return raw, raw.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        why = e.strerror or str(e) if isinstance(e, OSError) else f"not valid UTF-8: {e.reason}"
        raise ValueError(f"cannot read: {why}") from None


def start_reloader(a, cli: list[str], router, shared, engine_bin: str | None, known,
                   initial_text: str | None, initial_bytes: bytes | None, initial_checked: list[tuple],
                   initial_cfgs: list[dict | None], initial_replica_cfgs: dict[str, list[dict]]) -> None:
    """Start watching --config when --config-reload is enabled, warning if no --config file was given."""
    if not a.config_reload:
        return
    if not a.config:
        print(tagged("warning", "--config-reload has no effect without --config"), flush=True)
        return
    if initial_text is None:
        return
    reloader = ConfigReloader(
        a.config, cli, router, engine_bin=engine_bin, known=known, initial_text=initial_text,
        initial_bytes=initial_bytes, initial_checked=initial_checked, initial_cfgs=initial_cfgs,
        initial_replica_cfgs=initial_replica_cfgs, shared=shared,
    )
    shared.config_reloader = reloader
    if shared.config_text is not None:
        shared.config_text.reloader = reloader
    reloader.start()
