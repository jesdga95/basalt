"""Per-request read and decode progress for the resident engine."""
from __future__ import annotations

import threading
from functools import cached_property


class EngineProgress:
    @cached_property
    def _tl(self) -> threading.local:
        # Concurrent first reads must agree on the same container.
        return self.__dict__.setdefault("_tl", threading.local())

    # `last`: figures of the last DONE line; per thread with batch slots, since requests run concurrently.
    @property
    def last(self):
        if self.batch:
            return self._batch_stats.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            self._batch_stats.last = value

    # The batch windows of the engine run in progress on this thread: (windows, tokens in them), counted from its
    # `BT` lines. Only the live figure of the status page; a finished request's windows are the engine's own (`windows`
    # on DONE and BDONE), which also cover its solo runs and every pass.
    def window_stats(self) -> tuple[int, int]:
        tl = self._tl
        return getattr(tl, "windows", 0), getattr(tl, "tokens", 0)

    def _count_window(self, tokens: int) -> None:
        tl = self._tl
        tl.windows, tl.tokens = getattr(tl, "windows", 0) + 1, getattr(tl, "tokens", 0) + tokens

    def _reset_windows(self) -> None:
        tl = self._tl
        tl.windows = tl.tokens = 0

    # `read_ms`: prompt-read time of the request in progress, summed over its engine runs (per thread with batch slots).
    @property
    def read_ms(self) -> float:
        if self.batch:
            return self._batch_stats.read_ms
        return self.__dict__.get("_read_ms", 0.0)

    @read_ms.setter
    def read_ms(self, value: float):
        self.__dict__["_read_ms"] = value
        if self.batch:
            self._batch_stats.read_ms = value

    # `read_tokens`: prompt tokens actually read by the request in progress, summed over its engine runs.
    @property
    def read_tokens(self) -> int | None:
        if self.batch:
            return self._batch_stats.read_tokens
        return self.__dict__.get("_read_tokens")

    @read_tokens.setter
    def read_tokens(self, value: int | None):
        self.__dict__["_read_tokens"] = value
        if self.batch:
            self._batch_stats.read_tokens = value

    # Net read milliseconds and tokens across the request's reporting runs. None means no run reported them.
    @property
    def net_read(self) -> tuple[float, int] | None:
        if self.batch:
            return self._batch_stats.net_read
        return self.__dict__.get("_net_read")

    @net_read.setter
    def net_read(self, value: tuple[float, int] | None):
        if self.batch:
            self._batch_stats.net_read = value
        else:
            self.__dict__["_net_read"] = value

    # The prompt read of the request in progress on this thread (`progress` is shared only while reading):
    # {"read", "total", "ms"} from its PP/PL lines and "cache" from its RESUME line.
    def prompt_progress(self) -> dict:
        state = dict(getattr(self._tl, "state", None) or {})
        prior = state.pop("yielded", None)
        if prior is not None:
            # RESUME and PP/PL describe this run. A checkpoint can put it behind what the stream already saw.
            cache, reached, elapsed = prior
            state["read"] = max(reached, state.get("cache", 0), state.get("read", 0))
            state["cache"] = cache
            state["ms"] = elapsed + state.get("ms", 0)
        return state

    @property
    def owns_progress(self) -> bool:
        """Only the current reader can show the shared figures on its slot's console line."""
        return getattr(self._tl, "reading", False)

    def _note_read(self, f: list[str]) -> None:
        """A `PP`/`PL <position> <total> <ms> <tok/s>` line: this thread's read, as well as `progress`."""
        self.progress = (int(f[1]), int(f[2]))
        tl = self._tl
        tl.reading = True
        state = dict(getattr(tl, "state", None) or {})
        state.update(read=int(f[1]), total=int(f[2]))
        try:
            state["ms"] = float(f[3])
        except (IndexError, ValueError):
            pass
        tl.state = state

    def _note_resume(self, line: str) -> None:
        """A `RESUME <reused> [<prompt> <max_new>]` line: reused tokens and post-respell prompt/cap."""
        f = line.split()
        try:
            n = int(f[1])
        except (IndexError, ValueError):
            return
        update = {"cache": n}
        if len(f) >= 4:
            try:
                eff_prompt, eff_cap = int(f[2]), int(f[3])
                if eff_prompt > 0 and eff_cap > 0:
                    update["prompt"] = eff_prompt
                    update["cap"] = eff_cap
            except ValueError:
                pass
        tl = self._tl
        tl.state = {**(getattr(tl, "state", None) or {}), **update}

    def _set_resume_effective(self, eff_prompt: int | None, eff_cap: int | None) -> None:
        """Update this thread's live prompt/cap in logical pass coordinates after a batch sub-run commits."""
        tl = self._tl
        state = dict(getattr(tl, "state", None) or {})
        if eff_prompt is not None:
            state["prompt"] = eff_prompt
        if eff_cap is not None:
            state["cap"] = eff_cap
        tl.state = state

    def _reset_read(self) -> None:
        self._tl.state = None
        self._tl.reading = False

    def _start_read(self, yielded: tuple[int, int, float] | None = None) -> None:
        """Reset shared progress only once this request owns the prompt read."""
        self._end_read()
        self._reset_read()
        if yielded is not None:
            self._tl.state = {"yielded": yielded}

    def _end_read(self) -> None:
        """Retire the live figures, keeping this thread's final prompt_progress for its stream."""
        self._tl.reading = False
        self.progress = None
        self.prefill_tok_s_mean = None
