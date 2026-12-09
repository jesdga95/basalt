"""Anthropic messages events and their non-streaming collection."""
from __future__ import annotations

import json
import threading
import uuid

from serve.api import websearch
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, logprobs_part
from serve.frontend import Event
from serve.prompt import tokens_known
from serve.service import Service


def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None,
                     live=None, pin_session: bool = False, search=None):
    """`search` (search_events' state) makes this one pass of a web_search turn: the model's call of the search
    tool becomes a server_tool_use block the pass ends at, the envelope belongs to the whole turn (message_start
    once, message_delta and message_stop at its end), and what the pass wrote rides the state for the next
    pass's prompt."""
    mid = live.id if live else "msg_" + uuid.uuid4().hex[:24]

    def start():
        return "message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": svc.model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}

    def first_start():
        """message_start belongs to the turn: only a web_search turn's first pass sends it."""
        if search is None:
            return start()
        if search["passes"]:
            return None
        search["passes"] += 1
        return start()

    if search is not None:
        search["text"] = search["reasoning"] = ""
    # the start carries the prompt's token count: when the engine tokenizes, it opens once the engine has counted
    started = tokens_known(ids)
    if started:
        e = first_start()
        if e is not None:
            yield e
    index, open_kind, used_tool = (search["index"] if search is not None else -1), None, False
    # Basalt's logprobs (the Messages API has none): each delta carries the entries of its tokens, the thinking's,
    # the text's or its call's; what is left rides message_delta
    want_lp = req.get(LOGPROBS_KEY) is not None
    lps: dict = {"content": [], "reasoning": [], "tool": {}}
    calls = -1                                     # the tool_use block being written

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    def delta(d, channel):
        e = {"type": "content_block_delta", "index": index, "delta": d}
        if want_lp:
            e["logprobs"] = lps["tool"].pop(calls, []) if channel == "tool" else lps[channel]
            if channel != "tool":
                lps[channel] = []
        return "content_block_delta", e

    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came
    draining = False                               # a search's call closed: the pass runs to its end for its count,
    run = svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live,
                  pin_session=pin_session, stream_tools=bool(req.get("stream")))
    for kind, x in run:
        if not started and (kind != "ping" or tokens_known(ids)):
            started = True
            e = first_start()
            if e is not None:
                yield e
        if kind == "ping":
            yield None
            continue
        if draining and kind != "done":
            continue                               # what follows the call is dropped, the count is kept
        if kind == "logprobs":
            channel, entry, call = x
            (lps["tool"].setdefault(call, []) if channel == "tool" else lps[channel]).append(entry)
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield delta({"type": "input_json_delta", "partial_json": ev.text}, "tool")
                continue
            if search is not None and ev.kind == "tool_start" and ev.call is not None \
                    and ev.call.name == search["name"]:
                # the call of the search tool: its block is Anthropic's server_tool_use, and the pass ends at the
                # call's close for the search to run between passes (search_events continues the reply)
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = "server_tool_use"
                search["call_id"] = ev.call.id
                search["srv_id"] = "srvtoolu_" + uuid.uuid4().hex[:24]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": {
                    "type": "server_tool_use", "id": search["srv_id"], "name": search["name"]}}
                continue
            if search is not None and ev.kind == "tool_call" and ev.call is not None \
                    and (ev.call.name == search["name"] or ev.call.id == search.get("call_id")):
                if search.get("call_id") is None and open_kind != "server_tool_use":
                    # the call arrived whole (its tools do not stream): the server_tool_use block opens here
                    if open_kind is not None:
                        yield close()
                    index += 1
                    open_kind = "server_tool_use"
                    search["srv_id"] = "srvtoolu_" + uuid.uuid4().hex[:24]
                    yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": {
                        "type": "server_tool_use", "id": search["srv_id"], "name": search["name"]}}
                    yield delta({"type": "input_json_delta",
                                 "partial_json": json.dumps(ev.call.arguments or {}, ensure_ascii=False)}, "tool")
                if open_kind is not None:
                    yield close()
                    open_kind = None
                search["index"] = index
                search["uses"] += 1
                search["pending"] = _pending_search(search, ev.call)
                search["call_id"] = None
                draining = True
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            if search is not None and ev.text and ev.kind in ("content", "reasoning"):
                search["text" if ev.kind == "content" else "reasoning"] += ev.text
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                calls += want == "tool_use"
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield delta({"type": "thinking_delta", "thinking": ev.text}, "reasoning")
            elif want == "text":
                yield delta({"type": "text_delta", "text": ev.text}, "content")
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield delta({"type": "input_json_delta",
                             "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}, "tool")
        else:
            if open_kind is not None:
                yield close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                {"stop": "end_turn", "length": "max_tokens"}.get(x["finish"], "end_turn")   # cancel, error, disconnect
            # input_tokens excludes the cached part, which is cache_read_input_tokens
            reused = min(x.get("reused") or 0, len(ids))
            last = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                    "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                              "output_tokens": x["completion_tokens"]}}
            if x.get("timings"):
                last["timings"] = x["timings"]         # llama.cpp's field: the speed its clients show
            if want_lp:                             # entries no delta took (a call's closing markup)
                last["logprobs"] = logprobs_part(lps["content"], lps["reasoning"], lps["tool"])
            if search is not None:
                # the turn's envelope goes out at its end (search_events): this pass only feeds it
                search["index"] = index
                search["stop"], search["stop_sequence"] = stop, x.get("stop_sequence")
                search["out"] += x["completion_tokens"]
                search["fresh"] += len(ids) - reused
                search["reused"] += reused
                if x.get("timings"):
                    search["timings"] = x["timings"]
                if want_lp and "logprobs" in last:
                    search["lp"].append(last["logprobs"])
                return
            yield "message_delta", last
            yield "message_stop", {"type": "message_stop"}


def _pending_search(search: dict, call) -> dict:
    """What search_events runs between passes when the model called the search tool: the query (or the error code
    it is over the limit with), and the assistant turn this pass wrote, for the next pass's prompt."""
    arguments = call.arguments if isinstance(call.arguments, dict) else {}
    assistant = {"role": "assistant", "content": search.get("text") or ""}
    if search.get("reasoning"):
        assistant["reasoning_content"] = search["reasoning"]
    assistant["tool_calls"] = [{"function": {"name": search["name"], "arguments": arguments},
                                "_call_id": call.id}]
    pending = {"id": search["srv_id"], "call_id": call.id, "assistant": assistant}
    if search["uses"] > search["limit"]:
        pending["code"] = "max_uses_exceeded"
    else:
        pending["query"] = arguments.get("query")
    return pending


def _search_code(pending: dict) -> str | None:
    """Why a pending search cannot run as the model asked, or None when it can."""
    if pending.get("code"):
        return pending["code"]
    query = pending.get("query")
    if not isinstance(query, str) or not query.strip():
        return "invalid_tool_input"
    if len(query) > websearch.QUERY_MAX:
        return "query_too_long"
    return None


def search_events(svc: Service, req: dict, messages: list, tools, kw, max_new: int, search_cfg: dict, key: str,
                  cancel, ids, thinking, force=None, session=None, live=None, pin_session: bool = False,
                  image_access=None):
    """The Messages events of a request that carries the web_search server tool: one engine pass per stretch of
    reply, a search between the passes the model called the search tool for, and the results back in the messages
    for the next pass. A search's blocks go out in Anthropic's order (the pass's server_tool_use, then its result),
    and the turn's envelope (message_start, message_delta, message_stop) closes the whole of it."""
    state = {"name": search_cfg["name"], "limit": search_cfg["max_uses"] or websearch.TURN_MAX, "uses": 0,
             "index": -1, "passes": 0, "out": 0, "fresh": 0, "reused": 0, "lp": [], "stop": None,
             "stop_sequence": None, "timings": None, "errs": 0, "told": False}
    budget = max_new
    while True:
        for item in anthropic_events(svc, req, ids, thinking, tools, max_new, cancel, force=force, session=session,
                                     live=live, pin_session=pin_session, search=state):
            yield item
        force = None            # only the first pass is forced: a later one answers, or searches of its own
        pending = state.pop("pending", None)
        if pending is None:
            break                               # the model answered: the turn is over
        code = _search_code(pending)
        # a model that keeps calling after failures loops to its cap: the call after two failures in a row is
        # refused, the model gets one direct instruction to answer, and its next call ends the turn
        refuse = state["errs"] >= 2
        if refuse and code is None:
            code = "unavailable"
        results: list = []
        if code is None:
            box: list = []
            settled = threading.Event()

            def work():
                try:
                    box.append(websearch.deepseek_search(key, websearch.search_query(pending["query"], search_cfg)))
                except BaseException:
                    box.append(([], "unavailable"))
                finally:
                    settled.set()

            # the search runs off this thread, so the stream keeps beating while it does
            threading.Thread(target=work, daemon=True).start()
            while not settled.wait(websearch.BEAT_S):
                if cancel.is_set():
                    return
                yield None
            results, code = box[0]
        if code is None:
            block = websearch.result_block(pending["id"], results)
            text = websearch.results_text(results)
            state["errs"] = 0
        else:
            block = websearch.error_block(pending["id"], code)
            state["errs"] += 1
            text = f"Web search failed: {code}."
            if code == "max_uses_exceeded" or state["errs"] >= 2:
                text += " Do not search again; answer from the results you have."
        index = state["index"] + 1
        yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
        yield "content_block_stop", {"type": "content_block_stop", "index": index}
        state["index"] = index
        messages.append(pending["assistant"])
        messages.append({"role": "tool", "content": text, "_call_id": pending["call_id"]})
        if refuse:
            if state["told"]:
                state["stop"] = state["stop"] or "end_turn"
                break
            # one direct instruction to answer before the turn ends on its next call, whatever it does
            state["told"] = True
            messages.append({"role": "user", "content": websearch.ANSWER_NOW})
        left = budget - state["out"]
        if left < 1:
            state["stop"] = state["stop"] or "max_tokens"
            break
        ids, thinking, max_new = svc.prepare(messages, tools, kw, left, image_access=image_access)
    usage = {"input_tokens": state["fresh"], "cache_read_input_tokens": state["reused"],
             "output_tokens": state["out"]}
    if state["uses"]:
        usage["server_tool_use"] = {"web_search_requests": state["uses"]}
    last = {"type": "message_delta",
            "delta": {"stop_reason": state["stop"] or "end_turn", "stop_sequence": state["stop_sequence"]},
            "usage": usage}
    if state["timings"]:
        last["timings"] = state["timings"]
    if state["lp"]:
        last["logprobs"] = _merge_logprobs(state["lp"])
    yield "message_delta", last
    yield "message_stop", {"type": "message_stop"}


def _merge_logprobs(parts: list) -> dict:
    """The passes' logprobs parts as one object in logprobs_part's shape: the answer's and the thinking's tokens
    in order, each tool call's its own."""
    content: list = []
    reasoning: list = []
    tools: dict = {}
    n = 0
    for part in parts:
        content.extend(part.get("content") or [])
        reasoning.extend(part.get("reasoning_content") or [])
        for call in part.get("tool_calls") or []:
            tools[n] = (tools.get(n) or []) + (call.get("content") or [])
            n += 1
    out = {"content": content}
    if reasoning:
        out["reasoning_content"] = reasoning
    if tools:
        out["tool_calls"] = [{"index": i, "content": tools[i]} for i in sorted(tools)]
    return out


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    lps, lps_reasoning, lps_tools, tool_n = None, [], {}, -1   # Basalt's logprobs, when the request asked
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "content_block_start" and e["content_block"]["type"] == "tool_use":
            tool_n += 1
        if "logprobs" in e:
            if lps is None:
                lps = []
            if name == "message_delta":
                part = e["logprobs"]
                lps.extend(part["content"])
                lps_reasoning.extend(part.get("reasoning_content") or [])
                for t in part.get("tool_calls") or []:
                    lps_tools.setdefault(t["index"], []).extend(t["content"])
            elif e["delta"]["type"] == "text_delta":
                lps.extend(e["logprobs"])
            elif e["delta"]["type"] == "thinking_delta":
                lps_reasoning.extend(e["logprobs"])
            else:
                lps_tools.setdefault(tool_n, []).extend(e["logprobs"])
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            try:
                b["input"] = json.loads(b.pop("_json") or "{}")
            except ValueError:                     # a call the output ended inside: it has no input to give
                blocks.pop()
        elif name == "message_delta":
            if msg is None:
                msg = {"id": "", "type": "message", "role": "assistant", "model": "", "content": [],
                       "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("timings"):
                msg["timings"] = e["timings"]
    if blocks and "_json" in blocks[-1]:
        blocks.pop()
    if msg is None:
        msg = {"id": "", "type": "message", "role": "assistant", "model": "", "content": [],
               "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}
    elif msg.get("stop_reason") is None:
        msg["stop_reason"] = "end_turn"
    msg["content"] = blocks
    if lps is not None:
        msg["logprobs"] = logprobs_part(lps, lps_reasoning, lps_tools)
    return msg
