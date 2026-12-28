"""The thinking of a reply: the loop watch, a pass's sampling, the cap a text prompt settles and the close that ends it."""
from __future__ import annotations

from collections import deque

from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.prompt import CTX_SLACK, overflow_error
from serve.service_core import WRAP_SOFT_MAX, pass_effective

_NGRAM_N = 5                # 5-token shingles spot short phrase loops and shuffled short-phrase loops
_NGRAM_LONG_N = 20          # longer span fallback when the trailing window has no line structure
_NGRAM_MIN_WINDOW = 512     # minimum trailing reasoning window for n-gram stagnation
_NGRAM_PCT = 92             # short 5-gram repeat threshold (%) before checking longer-span progress
_LONG_NGRAM_PCT = 60        # longer 20-gram repeat threshold (%) for single-line / long-paragraph text
_SPAN_REPEAT_PCT = 75       # repeated character share (%) over lines/blocks confirming multi-line stagnation
_LINE_MIN_COUNT = 8         # minimum completed non-empty lines in the trailing window for row-progress check
_BLOCK_MIN_COUNT = 4        # minimum multi-line paragraphs or indented records for block-progress check
_LINE_MAX_CHARS = 512       # cap per-line buffer so an unsplit line cannot grow without bound
_LONG_CHECK_STRIDE = 32     # amortize lazy longer-span confirmation while 5-grams stay saturated


def at_text_boundary(parser, detok) -> bool:
    """A pass can end between complete characters and tags. A parser must keep trimmable gaps out of buf."""
    return not parser.buf and not detok.pending()


def can_close_thinking(parser, detok) -> bool:
    return parser.state == "reasoning" and at_text_boundary(parser, detok)


def phase_sampling(sampling, thinking: bool, in_thinking: bool):
    """A pass's sampling and whether it runs at the thinking temperature. A request may run its thinking block at
    `thinking_temperature` and its answer at `temperature`. A pass that starts inside the block samples at the
    thinking temperature and keeps the closing tag with it (an engine that reads the reply's picks switches inside
    the window); the tag also ends the pass, so the next one starts in the answer phase and takes the answer
    temperature even on a model that cannot switch."""
    pass_sampling = sampling
    think_t = sampling.get("thinking_temperature") if sampling else None
    numeric = isinstance(think_t, (int, float)) and not isinstance(think_t, bool)
    phase_thinking = numeric and float(think_t) >= 0 and thinking and in_thinking
    if phase_thinking:
        pass_sampling = {**(sampling or {}), "temperature": float(think_t)}
    elif sampling and ("thinking_temperature" in sampling or "think_close" in sampling):
        pass_sampling = {k: v for k, v in sampling.items()
                         if k not in ("thinking_temperature", "think_close", "think_close_seq")}
    return pass_sampling, phase_thinking


def _repeated_unit_share(prior: list[str], recent: list[str]) -> tuple[int, int]:
    """(repeated_chars, total_chars) for `recent` text units against `prior` and earlier entries in `recent`."""
    seen = set(prior)
    rep = tot = 0
    for unit in recent:
        ch = len(unit)
        tot += ch
        if unit in seen:
            rep += ch
        else:
            seen.add(unit)
    return rep, tot


def _split_paragraphs(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Group non-empty stripped lines separated by blank lines into (end_tok, paragraph) pairs."""
    out: list[tuple[int, str]] = []
    cur: list[str] = []
    end_pos = 0
    for pos, raw in lines:
        s = raw.strip()
        if not s:
            if cur:
                out.append((end_pos, "\n".join(cur)))
                cur.clear()
        else:
            cur.append(s)
            end_pos = pos
    if cur:
        out.append((end_pos, "\n".join(cur)))
    return out


def _split_indented_blocks(lines: list[tuple[int, str]], min_indent: int) -> list[tuple[int, str]]:
    """Group indented records (e.g., pretty JSON objects or YAML items) into (end_tok, block) pairs."""
    out: list[tuple[int, str]] = []
    cur: list[str] = []
    end_pos = 0
    has_child = False
    for pos, raw in lines:
        if not raw.strip():
            continue
        ind = len(raw) - len(raw.lstrip())
        s = raw.rstrip()
        if ind <= min_indent:
            if cur and has_child:
                # Include a closing delimiter line (e.g. `},`) with the record it closes
                if s.lstrip()[:1] in "})]":
                    cur.append(s)
                    out.append((pos, "\n".join(cur)))
                    cur, has_child = [], False
                else:
                    out.append((end_pos, "\n".join(cur)))
                    cur, end_pos, has_child = [s], pos, False
            elif cur:
                out.append((end_pos, "\n".join(cur)))
                cur, end_pos = [s], pos
            else:
                cur, end_pos = [s], pos
        else:
            cur.append(s)
            end_pos = pos
            has_child = True
    if cur:
        out.append((end_pos, "\n".join(cur)))
    return out


class ThinkWatch:
    """Reads a reply's thinking for a loop: one token repeated, stagnant n-grams without longer-span progress,
    or code blocks piling up."""

    def __init__(self, limit: int = 256):
        self.limit = limit
        self.run_id, self.run_n = None, 0       # the token the thinking is repeating, and how often in a row
        self.fences, self.carry = 0, ""         # ``` fences counted across token boundaries in reasoning
        self._window = max(_NGRAM_MIN_WINDOW, limit * 3) if limit else 0
        self._history = self._window * 4
        self._threshold = (self._window * _NGRAM_PCT + 99) // 100
        self._tok_n = 0
        self._since_nl = 0
        self._ids: deque[int] = deque(maxlen=self._history)
        self._tail: deque[int] = deque(maxlen=_NGRAM_N)
        self._hist: deque[tuple[int, ...]] = deque()
        self._hist_cnt: dict[tuple[int, ...], int] = {}
        self._rep_win: deque[int] = deque()
        self._rep_hits = 0
        self._line_buf = ""
        self._lines: deque[tuple[int, str]] = deque(maxlen=self._history)   # (tok_n, raw_line_without_nl)
        self._long_checked_at = -_LONG_CHECK_STRIDE
        self._long_stagnant = False

    def token(self, t, reasoning: bool) -> None:
        """One generated token, read while the parser is (or is not) inside the thinking."""
        if not self.limit:
            return
        if not reasoning:
            self.run_n = 0
            if self._tok_n or self._line_buf:
                self._reset_ngram()
            return
        tid = int(t)
        self.run_n = self.run_n + 1 if tid == self.run_id else 1
        self.run_id = tid
        self._tok_n += 1
        self._since_nl += 1
        self._ids.append(tid)
        self._tail.append(tid)
        if len(self._tail) < _NGRAM_N:
            return
        g = tuple(self._tail)
        seen = self._hist_cnt.get(g, 0)
        rep = 1 if seen else 0
        self._hist.append(g)
        self._hist_cnt[g] = seen + 1
        if len(self._hist) > self._history:
            old = self._hist.popleft()
            left = self._hist_cnt[old] - 1
            if left:
                self._hist_cnt[old] = left
            else:
                del self._hist_cnt[old]
        self._rep_win.append(rep)
        self._rep_hits += rep
        if len(self._rep_win) > self._window:
            self._rep_hits -= self._rep_win.popleft()

    def _feed_lines(self, piece: str) -> None:
        """Buffer completed lines (preserving blank lines and indentation) for lazy longer-span checks."""
        if not piece:
            return
        if "\n" not in piece:
            if len(self._line_buf) < _LINE_MAX_CHARS:
                self._line_buf += piece[:_LINE_MAX_CHARS - len(self._line_buf)]
            return
        self._since_nl = 0
        parts = (self._line_buf + piece).split("\n")
        self._line_buf = parts[-1][:_LINE_MAX_CHARS]
        for raw in parts[:-1]:
            self._lines.append((self._tok_n, raw[:_LINE_MAX_CHARS]))
        while self._lines and self._tok_n - self._lines[0][0] > self._history:
            self._lines.popleft()

    def _no_long_span_progress(self) -> bool:
        """Confirm that the trailing window lacks progress over longer spans (blocks, lines, or 20-grams)."""
        if self._tok_n - self._long_checked_at < _LONG_CHECK_STRIDE:
            return self._long_stagnant
        self._long_checked_at = self._tok_n
        cutoff = self._tok_n - self._window
        lines = list(self._lines)
        recent_raw = [ln for pos, ln in lines if pos > cutoff]
        recent_nonempty = [ln.strip() for ln in recent_raw if ln.strip()]

        if len(recent_nonempty) >= _LINE_MIN_COUNT and self._since_nl < self._window // 2:
            # 1. Multi-line paragraphs separated by blank lines (e.g., bulleted records vs shuffled short phrases)
            if any(not ln.strip() for ln in recent_raw):
                paras = _split_paragraphs(lines)
                r_paras = [b for pos, b in paras if pos > cutoff]
                if len(r_paras) >= _BLOCK_MIN_COUNT:
                    p_paras = [b for pos, b in paras if pos <= cutoff]
                    rep, tot = _repeated_unit_share(p_paras, r_paras)
                    if tot > 0 and rep * 100 < tot * _SPAN_REPEAT_PCT:
                        self._long_stagnant = False
                        return False
            # 2. Indented multi-line records (e.g., pretty JSON objects or YAML items)
            indents = {len(ln) - len(ln.lstrip()) for ln in recent_raw if ln.strip()}
            if len(indents) >= 2:
                min_ind = min(indents)
                blocks = _split_indented_blocks(lines, min_ind)
                r_blocks = [b for pos, b in blocks if pos > cutoff]
                if len(r_blocks) >= _BLOCK_MIN_COUNT and any("\n" in b for b in r_blocks):
                    p_blocks = [b for pos, b in blocks if pos <= cutoff]
                    rep, tot = _repeated_unit_share(p_blocks, r_blocks)
                    if tot > 0 and rep * 100 < tot * _SPAN_REPEAT_PCT:
                        self._long_stagnant = False
                        return False
            # 3. Line-by-line rows (e.g., truth tables, CSV, Markdown tables)
            prior_nonempty = [ln.strip() for pos, ln in lines if pos <= cutoff and ln.strip()]
            rep, tot = _repeated_unit_share(prior_nonempty, recent_nonempty)
            self._long_stagnant = tot > 0 and rep * 100 >= tot * _SPAN_REPEAT_PCT
            return self._long_stagnant

        # 4. Single-line / long-paragraph fallback: check 20-gram repetition on the bounded token ring
        arr = tuple(self._ids)
        n2 = _NGRAM_LONG_N
        if len(arr) < self._window + n2:
            self._long_stagnant = False
            return False
        start_tail = len(arr) - self._window
        seen = {arr[i:i + n2] for i in range(0, start_tail - n2 + 1)}
        rep = 0
        tot = self._window - n2 + 1
        for i in range(start_tail, len(arr) - n2 + 1):
            g = arr[i:i + n2]
            if g in seen:
                rep += 1
            else:
                seen.add(g)
        self._long_stagnant = rep * 100 >= tot * _LONG_NGRAM_PCT
        return self._long_stagnant

    def loop_reason(self) -> str:
        """Why the thinking's token stream has looped ("" when it has not, or when disabled)."""
        if not self.limit:
            return ""
        if self.run_n >= self.limit:
            return f"repeated one token {self.run_n} times"
        if len(self._rep_win) == self._window and self._rep_hits >= self._threshold and self._no_long_span_progress():
            return f"repeated {_NGRAM_N}-grams ({self._rep_hits}/{self._window} tokens)"
        return ""

    def stagnated(self, piece: str, reasoning: bool, max_codeblocks: int) -> str:
        """Why the thinking has stalled on code blocks ("" when it has not) after this piece of text."""
        if not reasoning:
            self.reset_fences()
        else:
            if self.limit and piece:
                self._feed_lines(piece)
            if max_codeblocks and piece:
                scan = self.carry + piece
                pos = 0
                while True:
                    idx = scan.find("```", pos)
                    if idx < 0:
                        break
                    self.fences += 1
                    pos = idx + 3
                rem = scan[pos:]
                self.carry = rem[-2:] if rem.endswith("`") else ""
                if (self.fences // 2) >= max_codeblocks and (self.fences % 2) == 0:
                    return f"completed {self.fences // 2} code blocks"
        return ""

    def _reset_ngram(self) -> None:
        self._tok_n = 0
        self._since_nl = 0
        self._ids.clear()
        self._tail.clear()
        self._hist.clear()
        self._hist_cnt.clear()
        self._rep_win.clear()
        self._rep_hits = 0
        self._line_buf = ""
        self._lines.clear()
        self._long_checked_at = -_LONG_CHECK_STRIDE
        self._long_stagnant = False

    def reset_fences(self) -> None:
        self.fences, self.carry = 0, ""
        self._reset_ngram()


class ServiceThink:
    """Service's thinking control inside a run: what a pass settles and how the thinking is closed."""

    def _wrap_at_budget(self, soft, capped, pass_last0, cap, max_new, n, seg_len, rest_of_ctx) -> bool:
        """Close immediately if little answer room remains. Otherwise let the engine finish its window."""
        if capped or soft is None:
            return True
        _, live_room, _ = pass_effective(self.engine, pass_last0, cap, max_new, n, seg_len,
                                         rest_of_ctx=rest_of_ctx, live=True)
        if live_room - self.wrap_up_cost() < 2 * WRAP_SOFT_MAX:
            return True
        soft.set()
        return False

    def _settle_text_cap(self, ids, thinking, max_new, cap, n_pass0, budget, budget_ready, budget_asked):
        """The engine settles a text prompt's output cap before its first token. It answers with the cap of this pass:
        only a number below what the pass asked for is a clip (the context's room), and it lowers the total. A pass
        capped by the thinking budget comes back as the budget and must not replace the client's cap. Returns
        (max_new, cap, budget, budget_ready)."""
        # the engine checked this pass's cap, which a thinking budget may have lowered:
        # the whole cap must fit before a token goes out, as an id prompt's does
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        if not ids.clip and ctx > 0 and ids.n + CTX_SLACK + max_new > ctx:
            raise overflow_error(ids.n, max_new, ctx)
        if ids.max_new and ids.max_new < cap:
            max_new = min(max_new, n_pass0 + ids.max_new)
            cap = ids.max_new
            if thinking and budget_ready:   # a budget set from the cap the engine cut
                budget, budget_ready = budget_asked, False
        # When pass 1 was capped by the thinking budget (cap < room), ids.max_new came back
        # unclipped and max_new stayed at ctx - CTX_SLACK; lower it to the actual room left
        # after ids.n so a wrap-up continuation pass does not overflow the context (#595).
        if ids.clip:
            ctx_now = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
            room = ctx_now - CTX_SLACK - ids.n
            if room >= 1:
                max_new = min(max_new, n_pass0 + room)
        return max_new, cap, budget, budget_ready

    def _continuation(self, *, ended_thinking, wrap, resumed, quoted, force, room_left, parser, tail, n, thought,
                      thinking_n, looped, asked, reopened, loop_reason, run_n, marker, answer_lead=None):
        """The token ids a pass that stopped early goes on with: the thinking closed (the turn ended in it, the budget
        or a loop or answer now wrapped it up), nothing (the pass stopped at a split tag or character), a quoted
        marker, or the forced call's opening. The next prompt extends this one, so the engine keeps its prefix.
        Returns (extra, close_n, force, stop): `close_n` the ids that close the thinking, `force` what is left to
        force, `stop` "stop" or "room" when the continuation leaves no room to answer, else None."""
        close_n = 0
        lead = self.dialect.answer_lead if answer_lead is None else answer_lead
        if ended_thinking:
            if (self.dialect.thinks_in_blocks or self.dialect.closes_message_for_call) and force:
                close_ids = self.tok.encode(self.dialect.reasoning_close, parse_special=True)
                close_n = len(close_ids)
                extra = close_ids + self.tok.encode(force, parse_special=True)
            else:
                extra = self.tok.encode(self.dialect.reasoning_close + (force or lead), parse_special=True)
            force = None
            if room_left - len(extra) < 1:
                return extra, close_n, force, "stop"
            print("[server] the model ended while thinking, closing it for an answer", flush=True)
        elif wrap:
            close = self.dialect.reasoning_close if looped or asked else \
                (self.wrap_up_text() or self.dialect.reasoning_close)

            def closing(text):
                if (self.dialect.thinks_in_blocks or self.dialect.closes_message_for_call) and force:
                    ids = self.tok.encode(text, parse_special=True)
                    return ids, len(ids), ids + self.tok.encode(force, parse_special=True)
                return [], 0, self.tok.encode(text + (force or lead), parse_special=True)
            close_ids, close_n, extra = closing(close)
            if close != self.dialect.reasoning_close and (
                    room_left - len(extra) < 1 or not self.wrap_up_fits(n + room_left)):
                # the wrap-up must not cost the answer its room: a small cap closes the thinking plainly
                close_ids, close_n, extra = closing(self.dialect.reasoning_close)
            force = None
            if room_left - len(extra) < 1:
                return extra, close_n, force, "room"        # no room to answer: "length"
            if asked:
                print(f"[server] answer now: closing the thinking after {thinking_n} tokens", flush=True)
            elif looped:
                print(f"[server] thinking {loop_reason or f'repeated one token {run_n} times'}, ending it", flush=True)
            elif reopened:
                print(f"[server] thinking reopened after {thinking_n} tokens with no answer or call, closing it and forcing a call", flush=True)
            else:
                print(f"[server] thinking budget reached ({thought} tokens), wrapping up", flush=True)
        elif resumed:
            extra = []
        elif quoted:
            # the marker as text, so the prompt does not hand the model its own turn-end token
            extra = self.tok.encode(marker, parse_special=False)
            if room_left - len(extra) < 1:
                return extra, close_n, force, "stop"
            print(f"[server] the answer ended inside a quote, continuing after {marker}", flush=True)
        else:
            # the thinking closed itself: the call opens after the blank line the template puts
            # before a call (or after closing an open block on a block-structured dialect)
            if ((self.dialect.thinks_in_blocks or self.dialect.closes_message_for_call)
                    and (parser.state == "content"
                         or getattr(parser, "unmatched_empty_call", lambda: False)())):
                close_ids = self.tok.encode(self.dialect.reasoning_close, parse_special=True)
                close_n = len(close_ids)
                extra = close_ids + self.tok.encode(force, parse_special=True)
            elif self.dialect.closes_message_for_call and parser.state == "header":
                prefix = parser.message_prefix()
                close_ids = self.tok.encode(prefix, parse_special=True) if prefix else []
                close_n = len(close_ids)
                extra = close_ids + self.tok.encode(force, parse_special=True)
            else:
                text = "\n" * max(0, self.dialect.call_newlines - (len(tail) - len(tail.rstrip("\n")))) + force
                extra = self.tok.encode(text, parse_special=True)
            force = None
            if room_left - len(extra) < 1:
                return extra, close_n, force, "room"        # no room for the call: "length"
        return extra, close_n, force, None

    def _ban_reasoning(self, sampling):
        """Keep the answer phase after a forced close by banning the thinking header for this turn."""
        if self.dialect.reasoning_ban:
            info = getattr(self.engine, "info", None)
            if getattr(self.engine, "batch", 0):
                allowed = isinstance(info, dict) and info.get("slot_bias") and info.get("logit_bias")
            else:
                allowed = not (isinstance(info, dict) and "context" in info and not info.get("logit_bias"))
            if allowed:
                ban_ids = self.tok.encode(self.dialect.reasoning_ban, parse_special=True)
                if len(ban_ids) == 1:
                    bias = dict((sampling or {}).get(BIAS_KEY) or {})
                    bias[ban_ids[0]] = -100.0
                    sampling = {**(sampling or {}), BIAS_KEY: bias}
        return sampling
