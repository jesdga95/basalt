"""The thinking of a reply: the loop watch, a pass's sampling, the cap a text prompt settles and the close that ends it."""
from __future__ import annotations

import collections
import re

from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.prompt import CTX_SLACK, overflow_error
from serve.service_core import WRAP_SOFT_MAX, pass_effective


def at_text_boundary(parser, detok) -> bool:
    """A pass can end between complete characters and tags. A parser must keep trimmable gaps out of buf."""
    return not parser.buf and not detok.pending()


def can_close_thinking(parser, detok) -> bool:
    return parser.state == "reasoning" and at_text_boundary(parser, detok)


LOOP_CHECK_EVERY = 256          # reasoning tokens between repeated-passage checks
LOOP_TEXT_WIDTH = 12            # words in a repeated passage
LOOP_TEXT_WINDOW = 2000         # the share of the latest reasoning words the coverage is taken over
LOOP_TEXT_HISTORY_WORDS = 30000  # how far back the passages are counted
LOOP_TEXT_TAIL_CHARS = 2048
LOOP_TEXT_TAIL_PERIOD = 64


def reasoning_repeat_coverage(text: str) -> float:
    """The share of the latest reasoning words inside 12-word passages seen at least three times.

    A periodic tail catches a single repeated long word (a digit run has no word break).  The literal
    view is intentional: a recomputation loop whose numbers change needs a different view."""
    tail = text[-LOOP_TEXT_TAIL_CHARS:].lower()
    if len(tail) == LOOP_TEXT_TAIL_CHARS and any(
            tail[p:] == tail[:-p] for p in range(1, LOOP_TEXT_TAIL_PERIOD + 1)):
        return 1.0
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-LOOP_TEXT_HISTORY_WORDS:]
    if len(words) < LOOP_TEXT_WINDOW:
        return 0.0
    grams = [tuple(words[i:i + LOOP_TEXT_WIDTH]) for i in range(len(words) - LOOP_TEXT_WIDTH + 1)]
    counts = collections.Counter(grams)
    covered = set()
    for i in range(len(words) - LOOP_TEXT_WINDOW, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + LOOP_TEXT_WIDTH))
    return len(covered) / LOOP_TEXT_WINDOW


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


LOOP_PERIOD = 64    # the longest passage, in tokens, whose back-to-back repeats count as a loop
LOOP_TIMES = 8      # a passage has to stand there this often as well: a long one needs more tokens than `thinking-loop-tokens`


class ThinkWatch:
    """Reads a reply's thinking for a loop: one token or a few words repeated, or code blocks piling up."""

    def __init__(self):
        self.run_id, self.run_n = None, 0       # the token the thinking is repeating, and how often in a row
        self.last: list = []                    # the thinking's last LOOP_PERIOD tokens
        self.same = [0] * (LOOP_PERIOD + 1)     # [p]: how many tokens in a row equal the one p places before them
        self.fences, self.carry = 0, ""         # ``` fences counted across token boundaries in reasoning

    def token(self, t, reasoning: bool) -> None:
        """One generated token, read while the parser is (or is not) inside the thinking."""
        if reasoning:
            self.run_n = self.run_n + 1 if t == self.run_id else 1
            self.run_id = t
            last, same = self.last, self.same
            for p, before in enumerate(reversed(last), 1):
                same[p] = same[p] + 1 if before == t else 0
            last.append(t)
            if len(last) > LOOP_PERIOD:
                del last[0]
        elif self.run_n:
            self.run_n = 0
            self.last, self.same = [], [0] * (LOOP_PERIOD + 1)

    def looping(self, limit: int) -> str:
        """Why the thinking counts as a loop ("" when it does not, or with `limit` 0): one token `limit` times in a row, or
        a passage of up to LOOP_PERIOD tokens, word for word and back to back, over `limit` tokens and LOOP_TIMES times."""
        if not limit:
            return ""
        if self.run_n >= limit:
            return f"repeated one token {self.run_n} times"
        if max(self.same) >= limit // 2:        # no period is near its bar otherwise
            for p in range(2, LOOP_PERIOD + 1):
                n = self.same[p] + p            # the first passage counts too
                if self.same[p] and n >= max(limit, LOOP_TIMES * p):
                    return f"repeated a passage of {p} tokens {n // p} times"
        return ""

    def stagnated(self, piece: str, reasoning: bool, max_codeblocks: int) -> str:
        """Why the thinking has stalled on code blocks ("" when it has not) after this piece of text."""
        if not reasoning:
            self.reset_fences()
        elif max_codeblocks and piece:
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

    def reset_fences(self) -> None:
        self.fences, self.carry = 0, ""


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
                      thinking_n, looped, passage_loop, asked, reopened, loop_reason, run_n, marker, answer_lead=None):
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
            close = self.dialect.reasoning_close if (looped or asked) and not passage_loop else \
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
