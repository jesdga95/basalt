"""Bounded, process-local Responses history. Callers supply the authenticated request scope."""
from __future__ import annotations

import copy
import json
import threading
import time
from collections import OrderedDict

from serve.api.responses import ResponsesError, new_id


class ResponseStore:
    def __init__(self, max_bytes: int, max_entries: int = 1024, ttl: float = 3600):
        self.max_bytes, self.max_entries, self.ttl = max_bytes, max_entries, ttl
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = threading.RLock()
        self.active = set()

    def _drop(self, key):
        entry = self.entries.pop(key)
        self.bytes -= entry[0]

    def _expire(self):
        now = time.monotonic()
        for key, entry in list(self.entries.items()):
            if now - entry[1] >= self.ttl:
                self._drop(key)

    def get(self, scope, rid):
        with self.lock:
            self._expire()
            entry = self.entries.get((scope, rid))
            if entry is None:
                raise ResponsesError("response not found or expired", "previous_response_id", "not_found", 404)
            return copy.deepcopy(entry[2])

    def delete(self, scope, rid):
        with self.lock:
            self.get(scope, rid)
            self._drop((scope, rid))
        return {"id": rid, "object": "response.deleted", "deleted": True}

    def create_conversation(self, scope):
        cid = new_id("conv")
        response = {"id": cid, "object": "conversation", "created_at": int(time.time()), "metadata": {}}
        self.put(scope, {"_response_store": True, "_response_history": [], "_response_conversation": cid},
                 {**response, "status": "completed", "output": []})
        return response

    def release(self, scope, req):
        conversation = req.get("conversation")
        if isinstance(conversation, dict):
            conversation = conversation.get("id")
        if isinstance(conversation, str):
            with self.lock:
                self.active.discard((scope, conversation))

    def prepare(self, scope, req):
        with self.lock:
            return self._prepare(scope, req)

    def _prepare(self, scope, req):
        """Replay only input/output history; instructions and tool declarations belong to this request."""
        req = copy.deepcopy(req)
        previous, conversation = req.get("previous_response_id"), req.get("conversation")
        if previous is not None and (not isinstance(previous, str) or not previous):
            raise ResponsesError("previous_response_id must be a non-empty string", "previous_response_id")
        if isinstance(conversation, dict):
            conversation = conversation.get("id")
        if conversation is not None and (not isinstance(conversation, str) or not conversation):
            raise ResponsesError("conversation must name a conversation id", "conversation")
        if previous and conversation:
            raise ResponsesError("conversation and previous_response_id are mutually exclusive", "conversation")
        if "store" in req and not isinstance(req["store"], bool):
            raise ResponsesError("store must be a boolean", "store")
        history = []
        if previous:
            history = self.get(scope, previous)["history"]
        elif conversation:
            with self.lock:
                self._expire()
                found = False
                for (owner, _), entry in reversed(self.entries.items()):
                    if owner == scope and entry[2].get("conversation") == conversation:
                        found = True
                        history = copy.deepcopy(entry[2]["history"])
                        break
                if not found:
                    raise ResponsesError("conversation not found or expired", "conversation", "not_found", 404)
        items = req.get("input")
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        if not isinstance(items, list):
            raise ResponsesError("input must be a string or an array", "input")
        req["input"] = history + items
        req["_response_history"] = copy.deepcopy(req["input"])
        if conversation:
            with self.lock:
                if (scope, conversation) in self.active:
                    raise ResponsesError("conversation already has an active response", "conversation", "conversation_busy", 409)
                self.active.add((scope, conversation))
        req["_response_conversation"] = conversation
        req["_response_store"] = req.get("store", True)
        return req

    def put(self, scope, req, response):
        if not req.get("_response_store") or response.get("status") not in ("completed", "incomplete"):
            return
        value = {"response": copy.deepcopy(response),
                 "history": req["_response_history"] + copy.deepcopy(response["output"]),
                 "conversation": req.get("_response_conversation")}
        size = len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
        with self.lock:
            self._expire()
            if size > self.max_bytes:
                # Without this turn, a conversation would silently replay an older history.
                cid = value["conversation"]
                if cid:
                    for old in [k for k, e in self.entries.items()
                                if k[0] == scope and e[2]["conversation"] == cid]:
                        self._drop(old)
                return
            key = (scope, response["id"])
            if key in self.entries:
                self._drop(key)
            while self.entries and (self.bytes + size > self.max_bytes or len(self.entries) >= self.max_entries):
                self._drop(next(iter(self.entries)))
            self.entries[key] = (size, time.monotonic(), value)
            self.bytes += size
