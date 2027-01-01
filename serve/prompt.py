"""A prompt sent to the engine as text: the engine tokenizes it (GENT) instead of the server.

`PromptText` stands where the id list used to: `len()` is the token count once the engine has said `PT` (before that
an estimate, good for a status line only), `ids()` tokenizes in Python for the paths that need the ids (a second
reply segment, engines that take ids), and `+` gives the id list those paths extend.
"""
from __future__ import annotations

import re
from itertools import chain

from serve.engine.errors import KvRoomRefused, split_err


FIT_PROMPT_RESERVE = 4096
CTX_SLACK = 8               # the engine rejects prompt + max_new + 8 > context
REPLY_KEY = "_reply"        # sampling key: the prompt's token count where the reply this request continues begins
ADAPTER_KEY = ("adapter",)  # an adapter entry's engine name; no string, so that no request body can hold it
CLIP_KEY = "_clip"          # an id continuation keeps the text prompt's permission to clip to the remaining room


class ContextOverflow(ValueError):
    """A context refusal with the counts needed by API-specific error messages."""

    def __init__(self, text: str, *, prompt: int, context: int, max_new: int | None = None):
        super().__init__(text)
        self.prompt, self.context, self.max_new = prompt, context, max_new

    def anthropic_text(self) -> str:
        maximum = self.context - CTX_SLACK - 1
        if self.max_new is None or self.prompt > maximum:
            return f"prompt is too long: {self.prompt} tokens > {maximum} maximum; {self}"
        return (f"input length and `max_tokens` exceed context limit: {self.prompt} + {self.max_new} "
                f"> {self.context - CTX_SLACK}; {self}")


def log_shortening(asked: int, cap: int, n: int, ctx: int) -> None:
    print(f"[server] max_tokens {asked} shortened to {cap}: the prompt ({n} tokens) leaves that much of the "
          f"context ({ctx})", flush=True)


def room_error(n: int, ctx: int) -> ContextOverflow:
    return ContextOverflow("request exceeds the context window: "
                      f"prompt ({n} tokens) leaves no room to answer in the context "
                      f"({ctx}); requests are never truncated", prompt=n, context=ctx)


def pictures_error(rows: dict[int, int], sizes: list[tuple[int, int]], ctx: int) -> ContextOverflow:
    """The pictures read so far, `rows` by their places among `sizes`, have more tokens than the context. `prompt` takes the
    others at the same tokens a pixel, none above the largest."""
    have, most, area = sum(rows.values()), max(rows.values()), [w * h for w, h in sizes]
    read = max(1, sum(area[i] for i in rows))
    rest = sum(min(most, have * a // read) for i, a in enumerate(area) if i not in rows)
    return ContextOverflow("request exceeds the context window: "
                      f"{len(rows)} of its {len(sizes)} pictures (a page read as a picture is one) already take {have} "
                      f"tokens, more than the context ({ctx}); requests are never truncated",
                      prompt=have + rest, context=ctx)


def overflow_error(n: int, max_new: int, ctx: int) -> ContextOverflow:
    room = ctx - CTX_SLACK - n
    return ContextOverflow("request exceeds the context window: "
                      f"prompt ({n} tokens) + max tokens ({max_new}) exceeds the context "
                      f"({ctx}); requests are never truncated. Send a smaller "
                      f"max_tokens (at most {max(0, room)} here), or start the server with "
                      "--fit-max-tokens (or set \"fit-max-tokens\": true in the \"engine\" section or a "
                      "model entry of the --config file) to shorten it to the room left",
                      prompt=n, context=ctx, max_new=max_new)


def kv_room_error(message: str) -> KvRoomRefused:
    """`message` is the engine's: the prompt's tokens and the KV pool's reason."""
    return KvRoomRefused(f"request exceeds the context window: {message}; requests are never truncated")


_SURROGATES = re.compile(r"[\ud800-\udfff]")


def replace_surrogates(text: str) -> str:
    # One replacement per surrogate keeps character spans and cuts aligned.
    return text if text.isascii() else _SURROGATES.sub("\ufffd", text)


class PromptText:
    def __init__(self, tokenizer, text: str, plain=(), tail: str = "", clip: bool = False, cuts=()):
        self.tok = tokenizer
        self.tail = replace_surrogates(tail)    # the forced opening of a call, encoded on its own like the engine does
        # Keep the measured boundaries fixed for the wire header and any later tokenization in Python.
        self.plain = tuple(map(tuple, plain))   # character spans of `body` where special-token text stays text
        self.cuts = tuple(cuts)                 # character offsets of `body` where tokenizing starts afresh
        try:
            self._measure(text)
        except UnicodeEncodeError:
            self._measure(replace_surrogates(text))
        self.clip = clip            # max_new is a cap: cut to the room the context leaves
        self.n: int | None = None   # prompt tokens, from the engine's PT line or the server's own tokenizer
        self.max_new: int | None = None   # the answer cap the engine settled on
        self.asked_max_new: int | None = None   # an explicit cap eligible for fitting, for the shortening log
        self._ids: list[int] | None = None

    def encode_ids(self) -> list[int]:
        """Tokenize without marking the engine's prompt count as settled (primed still awaits PT)."""
        ids = self.tok.encode(self.body, parse_special=True, plain=self.plain, cuts=self.cuts) \
            if self.plain or self.cuts else self.tok.encode(self.body, parse_special=True)
        if self.tail:
            ids = ids + self.tok.encode(self.tail, parse_special=True)
        return ids

    @property
    def text(self) -> str:
        """The exact text the header's byte count describes."""
        return self._text

    def ids(self) -> list[int]:
        if self._ids is None:
            self._ids = self.encode_ids()
            self.n = len(self._ids)
        return self._ids

    def __len__(self) -> int:
        if self.n is not None:
            return self.n
        return max(1, len(self.text) // 4)     # not yet counted: a display estimate

    def __add__(self, other):
        return self.ids() + list(other)

    def _measure(self, text: str) -> None:
        """Count the UTF-8 payload and both sets of byte offsets in one pass. Encoding also checks for surrogates."""
        self._text = text
        self.body = text[:len(text) - len(self.tail)] if self.tail else text
        if not self.plain and not self.cuts:
            self.nbytes = len(text) if text.isascii() else len(text.encode("utf-8"))
            self._at = {}
            return
        n = len(self.body)
        points = chain(self.cuts, chain.from_iterable(self.plain))
        norm = {p: p if 0 <= p <= n else (n if p > n else max(n + p, 0)) for p in points}
        if text.isascii():
            self.nbytes, self._at = len(text), norm
            return
        offsets: dict[int, int] = {}
        pos = byte_off = 0
        # The header's byte count includes the forced tail. Its offsets name only the body.
        for p in sorted(set(norm.values()) | {len(text)}):
            if p > pos:
                byte_off += len(text[pos:p].encode("utf-8"))
                pos = p
            offsets[p] = byte_off
        self.nbytes = byte_off
        self._at = {p: offsets[c] for p, c in norm.items()}

    def byte_spans(self) -> list[tuple[int, int]]:
        """The plain spans as byte offsets into the UTF-8 text."""
        return [(self._at[a], self._at[b]) for a, b in self.plain]

    def byte_cuts(self) -> list[int]:
        """The cuts as ascending byte offsets into the UTF-8 text."""
        return sorted({self._at[c] for c in self.cuts})

    def header_words(self) -> str:
        """The ` plain=a:b,...` and ` cut=c,...` words of the engine's PROMPT and GENT lines (empty when none)."""
        if not self._at:
            return ""
        spans, cuts = self.byte_spans(), self.byte_cuts()
        return ((" plain=" + ",".join(f"{a}:{b}" for a, b in spans) if spans else "") +
                (" cut=" + ",".join(map(str, cuts)) if cuts else ""))

    def set_counted(self, n: int, max_new: int, ctx: int | None = None) -> None:
        self.n, self.max_new = n, max_new
        if self.asked_max_new is not None and ctx is not None:
            room = ctx - CTX_SLACK - n
            if self.clip and max_new > 0 and 0 < room < self.asked_max_new:
                log_shortening(self.asked_max_new, room, n, ctx)
            self.asked_max_new = None

    def settle(self, n: int, max_new: int, ctx: int) -> int:
        """The answer cap for a prompt of `n` tokens counted by the engine, as the engine itself settles a text prompt:
        cut to the room the context leaves when clipping, else a ValueError when it does not fit."""
        room = ctx - CTX_SLACK - n
        if self.clip:
            if room < 1:
                raise room_error(n, ctx)
            max_new = min(max_new, room)
        elif max_new > room:
            raise overflow_error(n, max_new, ctx)
        self.set_counted(n, max_new, ctx)
        return max_new

    def resolve(self, max_new: int, ctx: int) -> tuple[list[int], int]:
        """(ids, max_new) for an engine that takes ids: the answer cap the engine would have settled on."""
        ids = self.ids()
        return ids, self.settle(len(ids), max_new, ctx)

    def explain(self, err: str) -> str:
        """The engine's ERR text in the server's words, as the id path would have raised it: a coded context error
        (the engine's own fields) becomes the API's message, any other error is shown as the engine worded it."""
        code, f, message = split_err(err)
        if code == "context_overflow" and "slot" not in f and {"prompt", "max_new", "context"} <= f.keys():
            self.n = f["prompt"]
            return str(overflow_error(f["prompt"], f["max_new"], f["context"]))
        if code == "context_no_room" and {"prompt", "context"} <= f.keys():
            self.n = f["prompt"]
            return str(room_error(f["prompt"], f["context"]))
        if code == "context_kv_room" and "prompt" in f:
            self.n = f["prompt"]
            return str(kv_room_error(message))
        return message


def fit_turns(messages, ctx: int, render) -> PromptText:
    """Find a recent suffix of whole turns. Render every candidate with the same tools and template."""
    prompt = render(messages)
    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(starts) < 2:
        return prompt
    available = ctx - CTX_SLACK
    # On small contexts the full reserve would discard all history even on a short chat.
    budget = available - (FIT_PROMPT_RESERVE if available > FIT_PROMPT_RESERVE else 1)
    if len(prompt.encode_ids()) <= budget:
        return prompt

    # Try one turn first. Exponential search and then bisection avoid reencoding a long history once per turn.
    last = len(starts) - 1
    lo, hi = 0, None
    while hi is None or hi > lo + 1:
        drop = min(last, max(1, 2 * lo)) if hi is None else (lo + hi) // 2
        start = starts[drop]
        kept = [m for m in messages[:start] if m["role"] in ("system", "developer")] + messages[start:]
        candidate = render(kept)
        n = len(candidate.encode_ids())
        if n <= budget or drop == last:
            prompt, count, removed = candidate, n, len(messages) - len(kept)
            hi = drop
        else:
            lo = drop
    if count < available:
        print(f"[server] fit-prompt: dropped {removed} oldest message(s); prompt {count} tokens "
              f"leaves room in the context ({ctx})", flush=True)
    return prompt


def tokens_known(prompt) -> bool:
    """False for a text prompt whose token count is not settled yet, by the engine's count or the server's own."""
    return not isinstance(prompt, PromptText) or prompt.n is not None


def primed(events, prompt):
    """`events` (a generator) advanced until a text prompt's token count is settled, so an error the count finds (a
    prompt over the context) is raised before a stream's headers go out, as it was when the server counted the
    tokens. The items read on the way are replayed first. A prompt that is not text needs no wait."""
    if not isinstance(prompt, PromptText) or tokens_known(prompt):
        return events
    held, later = [], None
    try:
        while not tokens_known(prompt):
            held.append(next(events))
    except StopIteration:
        pass
    except ValueError:
        events.close()
        raise
    except BaseException as e:      # a dead engine and the like reach the stream as they always did
        later = e

    def replay():
        try:
            yield from held
            if later is not None:
                raise later
            yield from events
        finally:
            events.close()
    return replay()
