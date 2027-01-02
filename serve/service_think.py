"""The thinking of a reply: the loop watch, a pass's sampling, the cap a text prompt settles and the close that ends it."""
from __future__ import annotations

from collections import deque
import hashlib

from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.prompt import CTX_SLACK, overflow_error
from serve.service_core import WRAP_SOFT_MAX, pass_effective

_NGRAM_N = 5                # 5-token shingles spot phrase loops, shuffled loops and longer-period repeats
_NGRAM_LONG_N = 20          # longer span fallback when the trailing window has no line or record structure
_NGRAM_MIN_WINDOW = 512     # minimum trailing reasoning window for n-gram stagnation
_NGRAM_PCT = 92             # short 5-gram repeat threshold (%) before checking longer-span progress
_LONG_NGRAM_PCT = 60        # longer 20-gram repeat threshold (%) for single-line / long-paragraph text
_SPAN_REPEAT_PCT = 75       # repeated character share (%) over lines/blocks/records confirming stagnation
_LINE_MIN_COUNT = 8         # minimum completed non-empty lines in the trailing window for row-progress check
_BLOCK_MIN_COUNT = 4        # minimum multi-line paragraphs or indented records for block-progress check
_FLAT_RECORD_MIN_COUNT = 2  # minimum single-line {...} records or ;-statements in the trailing window
_DIGEST_BYTES = 12          # 96-bit blake2b digest per unit: O(1) memory with no length truncation blindspot
_WS_BUF_MAX = 64            # bound pending internal whitespace between non-whitespace runs on a single span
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


class _SpanHash:
    """Streaming stripped-text hash and exact length in O(1) memory (no truncation blindspot on long lines/records)."""
    __slots__ = ("started", "indent", "first", "length", "_h", "_ws", "_ws_extra")

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.started = False
        self.indent = 0
        self.first = ""
        self.length = 0
        self._h = None
        self._ws = ""
        self._ws_extra = 0

    def feed(self, text: str) -> None:
        if not text:
            return
        if not self.started:
            stripped = text.lstrip()
            self.indent += len(text) - len(stripped)
            if not stripped:
                return
            self.started = True
            self.first = stripped[0]
            self._h = hashlib.blake2b(digest_size=_DIGEST_BYTES)
            text = stripped
        core = text.rstrip()
        if not core:
            room = _WS_BUF_MAX - len(self._ws)
            if room > 0:
                self._ws += text[:room]
                self._ws_extra += max(0, len(text) - room)
            else:
                self._ws_extra += len(text)
            return
        if self._ws or self._ws_extra:
            self._h.update(self._ws.encode("utf-8", "surrogatepass"))
            if self._ws_extra:
                self._h.update(f"\x00{self._ws_extra}".encode("ascii"))
            self.length += len(self._ws) + self._ws_extra
            self._ws = ""
            self._ws_extra = 0
        self._h.update(core.encode("utf-8", "surrogatepass"))
        self.length += len(core)
        tail_ws = text[len(core):]
        if tail_ws:
            self._ws = tail_ws[:_WS_BUF_MAX]
            self._ws_extra = max(0, len(tail_ws) - _WS_BUF_MAX)

    def finish(self) -> tuple[int, bool, int, bytes]:
        """Return (indent, is_closer, length, digest) for the completed stripped span and reset."""
        if not self.started:
            self.reset()
            return 0, False, 0, b""
        res = (self.indent, self.first in "})]", self.length, self._h.digest())
        self.reset()
        return res


def _repeated_unit_share(prior: list[tuple[object, int]], recent: list[tuple[object, int]]) -> tuple[int, int]:
    """(repeated_chars, total_chars) for `recent` (key, length) units against `prior` and earlier entries in `recent`."""
    seen = {key for key, _ in prior}
    rep = tot = 0
    for key, ch in recent:
        tot += ch
        if key in seen:
            rep += ch
        else:
            seen.add(key)
    return rep, tot


def _split_paragraphs(lines: list[tuple[int, int, bool, int, bytes]]) -> list[tuple[int, tuple[bytes, ...], int]]:
    """Group non-empty hashed lines separated by blank lines into (end_tok, key, total_chars) tuples."""
    out: list[tuple[int, tuple[bytes, ...], int]] = []
    cur: list[bytes] = []
    ch_sum = end_pos = 0
    for pos, _ind, _closer, ch, dig in lines:
        if ch == 0:
            if cur:
                out.append((end_pos, tuple(cur), ch_sum))
                cur.clear()
                ch_sum = 0
        else:
            cur.append(dig)
            ch_sum += ch
            end_pos = pos
    if cur:
        out.append((end_pos, tuple(cur), ch_sum))
    return out


def _split_indented_blocks(
    lines: list[tuple[int, int, bool, int, bytes]], min_indent: int
) -> list[tuple[int, tuple[tuple[int, bytes], ...], int]]:
    """Group indented records (e.g., pretty JSON objects or YAML items) into (end_tok, key, total_chars) tuples."""
    out: list[tuple[int, tuple[tuple[int, bytes], ...], int]] = []
    cur: list[tuple[int, bytes]] = []
    ch_sum = end_pos = 0
    has_child = False
    for pos, ind, is_closer, ch, dig in lines:
        if ch == 0:
            continue
        item = (ind, dig)
        if ind <= min_indent:
            if cur and has_child:
                # Include a closing delimiter line (e.g. `},`) with the record it closes
                if is_closer:
                    cur.append(item)
                    out.append((pos, tuple(cur), ch_sum + ch))
                    cur, ch_sum, has_child = [], 0, False
                else:
                    out.append((end_pos, tuple(cur), ch_sum))
                    cur, ch_sum, end_pos, has_child = [item], ch, pos, False
            elif cur:
                out.append((end_pos, tuple(cur), ch_sum))
                cur, ch_sum, end_pos = [item], ch, pos
            else:
                cur, ch_sum, end_pos = [item], ch, pos
        else:
            cur.append(item)
            ch_sum += ch
            end_pos = pos
            has_child = True
    if cur:
        out.append((end_pos, tuple(cur), ch_sum))
    return out


LOOP_PERIOD = 64    # the longest passage, in tokens, whose back-to-back repeats count as a loop
LOOP_TIMES = 8      # a passage has to stand there this often as well: a long one needs more tokens than `thinking-loop-tokens`


class ThinkWatch:
    """Reads a reply's thinking for a loop: one token repeated, exact short repeats back to back,
    stagnant n-grams without longer-span progress, or code blocks piling up."""

    def __init__(self, limit: int = 256):
        self.limit = limit
        self.run_id, self.run_n = None, 0       # the token the thinking is repeating, and how often in a row
        self.last: list = []                    # the thinking's last LOOP_PERIOD tokens
        self.same = [0] * (LOOP_PERIOD + 1)     # [p]: how many tokens in a row equal the one p places before them
        self.fences, self.carry = 0, ""         # ``` fences counted across token boundaries in reasoning
        self._window = max(_NGRAM_MIN_WINDOW, limit * 3) if limit else 0
        self._history = self._window * 4
        self._span = self._history + self._window     # keep a full history behind the trailing window
        self._threshold = (self._window * _NGRAM_PCT + 99) // 100
        self._tok_n = 0
        self._since_nl = 0
        self._ids: deque[int] = deque(maxlen=self._span)
        self._tail: deque[int] = deque(maxlen=_NGRAM_N)
        self._hist: deque[tuple[int, ...]] = deque()
        self._hist_cnt: dict[tuple[int, ...], int] = {}
        self._rep_win: deque[int] = deque()
        self._rep_hits = 0
        self._line_sh = _SpanHash()
        self._lines: deque[tuple[int, int, bool, int, bytes]] = deque(maxlen=self._span)  # (tok_n, ind, closer, len, dig)
        self._rec_depth = 0
        self._rec_sh = _SpanHash()
        self._records: deque[tuple[int, int, bytes]] = deque(maxlen=self._span)           # (tok_n, len, dig) for {...}
        self._stmt_sh = _SpanHash()
        self._stmts: deque[tuple[int, int, bytes]] = deque(maxlen=self._span)             # (tok_n, len, dig) for ;
        self._long_checked_at = -_LONG_CHECK_STRIDE
        self._long_stagnant = False

    def token(self, t, reasoning: bool) -> None:
        """One generated token, read while the parser is (or is not) inside the thinking."""
        if not self.limit:
            return
        if not reasoning:
            if self.run_n:
                self.run_n = 0
                self.last, self.same = [], [0] * (LOOP_PERIOD + 1)
            if self._tok_n or self._line_sh.started or self._rec_depth or self._stmt_sh.started:
                self._reset_ngram()
            return
        tid = int(t)
        self.run_n = self.run_n + 1 if tid == self.run_id else 1
        self.run_id = tid
        last, same = self.last, self.same
        for p, before in enumerate(reversed(last), 1):
            same[p] = same[p] + 1 if before == tid else 0
        last.append(tid)
        if len(last) > LOOP_PERIOD:
            del last[0]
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
        """Stream line, {...} record, and ;-statement hashes in O(1) memory for lazy longer-span checks."""
        if not piece:
            return
        if "\n" not in piece:
            self._line_sh.feed(piece)
            self._feed_flat_units(piece)
            return
        self._since_nl = 0
        parts = piece.split("\n")
        for seg in parts[:-1]:
            if seg:
                self._line_sh.feed(seg)
            ind, is_closer, ch_len, dig = self._line_sh.finish()
            self._lines.append((self._tok_n, ind, is_closer, ch_len, dig))
        if self._rec_depth:
            self._rec_depth = 0
            self._rec_sh.reset()
        if self._stmt_sh.started:
            self._stmt_sh.reset()
        if parts[-1]:
            self._line_sh.feed(parts[-1])
            self._feed_flat_units(parts[-1])
        while self._lines and self._tok_n - self._lines[0][0] > self._span:
            self._lines.popleft()

    def _feed_flat_units(self, seg: str) -> None:
        """Track single-line {...} records and ;-delimited statements via streaming hashes (no length cap)."""
        has_brace = "{" in seg or "}" in seg or self._rec_depth
        has_semi = ";" in seg
        if not has_brace and not has_semi:
            self._stmt_sh.feed(seg)
            return
        i = 0
        n = len(seg)
        while i < n:
            ch = seg[i]
            if ch == "{":
                if self._rec_depth == 0:
                    self._rec_sh.reset()
                self._rec_depth += 1
                self._rec_sh.feed("{")
                i += 1
            elif ch == "}" and self._rec_depth:
                self._rec_sh.feed("}")
                self._rec_depth -= 1
                if self._rec_depth == 0:
                    _, _, rlen, rdig = self._rec_sh.finish()
                    if rlen:
                        self._records.append((self._tok_n, rlen, rdig))
                i += 1
            elif ch == ";" and self._rec_depth == 0:
                self._stmt_sh.feed(";")
                _, _, slen, sdig = self._stmt_sh.finish()
                if slen > 1:
                    self._stmts.append((self._tok_n, slen, sdig))
                i += 1
            else:
                j = i + 1
                while j < n and seg[j] not in "{};":
                    j += 1
                chunk = seg[i:j]
                if self._rec_depth:
                    self._rec_sh.feed(chunk)
                else:
                    self._stmt_sh.feed(chunk)
                i = j
        while self._records and self._tok_n - self._records[0][0] > self._span:
            self._records.popleft()
        while self._stmts and self._tok_n - self._stmts[0][0] > self._span:
            self._stmts.popleft()

    def _no_long_span_progress(self) -> bool:
        """Confirm that the trailing window lacks progress over longer spans (blocks, records, lines, or 20-grams)."""
        if self._tok_n - self._long_checked_at < _LONG_CHECK_STRIDE:
            return self._long_stagnant
        self._long_checked_at = self._tok_n
        cutoff = self._tok_n - self._window
        lines = list(self._lines)
        recent_lines = [entry for entry in lines if entry[0] > cutoff]
        recent_nonempty = [(dig, ch) for _pos, _ind, _cl, ch, dig in recent_lines if ch > 0]

        if len(recent_nonempty) >= _LINE_MIN_COUNT and self._since_nl < self._window // 2:
            # 1. Multi-line paragraphs separated by blank lines (e.g., bulleted records vs shuffled short phrases)
            if any(entry[3] == 0 for entry in recent_lines):
                paras = _split_paragraphs(lines)
                r_paras = [(key, ch) for pos, key, ch in paras if pos > cutoff]
                if len(r_paras) >= _BLOCK_MIN_COUNT:
                    p_paras = [(key, ch) for pos, key, ch in paras if pos <= cutoff]
                    rep, tot = _repeated_unit_share(p_paras, r_paras)
                    if tot > 0 and rep * 100 < tot * _SPAN_REPEAT_PCT:
                        self._long_stagnant = False
                        return False
            # 2. Indented multi-line records (e.g., pretty JSON objects or YAML items).
            # Check the lowest indentation level and, if that only holds container delimiters (e.g. closing `]`),
            # also check the next indentation level where the records themselves live.
            indents = {entry[1] for entry in recent_lines if entry[3] > 0}
            if len(indents) >= 2:
                for min_ind in sorted(indents)[:-1][:2]:
                    blocks = _split_indented_blocks(lines, min_ind)
                    r_blocks = [(key, ch) for pos, key, ch in blocks if pos > cutoff]
                    if len(r_blocks) >= _BLOCK_MIN_COUNT and any(len(key) > 1 for key, _ in r_blocks):
                        p_blocks = [(key, ch) for pos, key, ch in blocks if pos <= cutoff]
                        rep, tot = _repeated_unit_share(p_blocks, r_blocks)
                        if tot > 0 and rep * 100 < tot * _SPAN_REPEAT_PCT:
                            self._long_stagnant = False
                            return False
                        break
            # 3. Line-by-line rows (e.g., truth tables, CSV, Markdown tables, one-per-line long records)
            prior_nonempty = [(dig, ch) for pos, _ind, _cl, ch, dig in lines if pos <= cutoff and ch > 0]
            rep, tot = _repeated_unit_share(prior_nonempty, recent_nonempty)
            self._long_stagnant = tot > 0 and rep * 100 >= tot * _SPAN_REPEAT_PCT
            return self._long_stagnant

        # 4. Single-line structured records ({...} objects) and ;-delimited statements (e.g., compact JSON, SQL)
        for units in (self._records, self._stmts):
            if units:
                r_units = [(dig, ch) for pos, ch, dig in units if pos > cutoff]
                if len(r_units) >= _FLAT_RECORD_MIN_COUNT:
                    p_units = [(dig, ch) for pos, ch, dig in units if pos <= cutoff]
                    rep, tot = _repeated_unit_share(p_units, r_units)
                    if tot >= self._window // 2:
                        self._long_stagnant = rep * 100 >= tot * _SPAN_REPEAT_PCT
                        return self._long_stagnant

        # 5. Single-line / long-paragraph fallback: check 20-gram repetition on the bounded token ring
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

    def looping(self, limit: int | None = None) -> str:
        """Why the thinking counts as a loop ("" when it does not, or with `limit` 0): one token `limit` times in a row,
        a passage of up to LOOP_PERIOD tokens word for word and back to back over `limit` tokens and LOOP_TIMES times,
        or repeated 5-grams over the trailing window confirmed by a longer-span progress check."""
        lim = self.limit if limit is None else limit
        if not lim:
            return ""
        if self.run_n >= lim:
            return f"repeated one token {self.run_n} times"
        if max(self.same) >= lim // 2:        # no period is near its bar otherwise
            for p in range(2, LOOP_PERIOD + 1):
                n = self.same[p] + p            # the first passage counts too
                if self.same[p] and n >= max(lim, LOOP_TIMES * p):
                    return f"repeated a passage of {p} tokens {n // p} times"
        if (self._window and len(self._rep_win) == self._window
                and self._rep_hits >= self._threshold and self._no_long_span_progress()):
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
        self._line_sh.reset()
        self._lines.clear()
        self._rec_depth = 0
        self._rec_sh.reset()
        self._records.clear()
        self._stmt_sh.reset()
        self._stmts.clear()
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
            if room >= 1 and n_pass0 + room < max_new:
                max_new = n_pass0 + room
                if thinking and budget_ready:
                    budget, budget_ready = budget_asked, False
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
