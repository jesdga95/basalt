"""CPU coverage of Responses continuation, isolation and bounded retention."""
import pytest
from serve.api.response_store import ResponseStore
from serve.api.responses import ResponsesError, input_messages


def complete(store, scope, request, rid="resp_a", output=None):
    req = store.prepare(scope, request)
    store.put(scope, req, {"id": rid, "status": "completed", "output": output or []})
    return req


def test_previous_tool_history_and_new_instructions():
    store = ResponseStore(10000)
    call = {"type": "function_call", "name": "read", "call_id": "c", "arguments": "{}"}
    complete(store, "a", {"input": "read file", "instructions": "old"}, output=[call])
    req = store.prepare("a", {"previous_response_id": "resp_a", "instructions": "new",
                              "input": [{"type": "function_call_output", "call_id": "c", "output": "contents"}]})
    messages = input_messages(req)
    assert messages[0]["content"] == "new"
    assert messages[-1]["role"] == "tool"
    assert "old" not in str(messages)
    assert "tools" not in req


def test_scope_and_store_false():
    store = ResponseStore(10000)
    complete(store, "a", {"input": "secret"})
    with pytest.raises(ResponsesError):
        store.get("b", "resp_a")
    complete(store, "a", {"input": "hidden", "store": False}, "resp_b")
    with pytest.raises(ResponsesError):
        store.get("a", "resp_b")
    assert store.delete("a", "resp_a")["deleted"]
    with pytest.raises(ResponsesError):
        store.get("a", "resp_a")


def test_conversation_and_unknown():
    store = ResponseStore(10000)
    conv = store.create_conversation("a")["id"]
    complete(store, "a", {"conversation": conv, "input": "first"})
    store.release("a", {"conversation": conv})
    req = store.prepare("a", {"conversation": {"id": conv}, "input": "second"})
    assert [i["content"] for i in req["input"]] == ["first", "second"]
    with pytest.raises(ResponsesError):
        store.prepare("b", {"conversation": conv, "input": "x"})
    with pytest.raises(ResponsesError):
        store.prepare("a", {"conversation": "unknown", "input": "x"})


def test_bounded_and_expired():
    store = ResponseStore(10000, max_entries=1)
    complete(store, "a", {"input": "one"})
    complete(store, "a", {"input": "two"}, "resp_b")
    with pytest.raises(ResponsesError):
        store.get("a", "resp_a")
    assert len(store.entries) == 1 and store.bytes <= store.max_bytes
    store.ttl = 0
    with pytest.raises(ResponsesError):
        store.get("a", "resp_b")
    assert store.bytes == 0


def test_conversation_busy_and_release():
    store = ResponseStore(10000)
    cid = store.create_conversation("a")["id"]
    request = {"conversation": cid, "input": "hello"}
    store.prepare("a", request)
    with pytest.raises(ResponsesError) as error:
        store.prepare("a", request)
    assert error.value.status == 409
    store.release("a", request)
    store.prepare("a", request)


@pytest.mark.parametrize("conversation", [None, "conv_shared"])
def test_oversized_turn_preserves_other_histories(conversation):
    store = ResponseStore(10000)
    cid = store.create_conversation("a")["id"]
    # The same conversation id can exist in another authenticated scope.
    for scope in ("a", "b"):
        complete(store, scope, {"input": "keep"}, f"resp_{scope}")
    for scope in ("a", "b"):
        store.put(scope, {"_response_store": True, "_response_history": [],
                          "_response_conversation": "conv_shared"},
                  {"id": "resp_shared", "status": "completed", "output": []})
    before = {key: entry for key, entry in store.entries.items()}
    store.put("a", {"_response_store": True, "_response_history": [{"role": "user", "content": "x" * 20000}],
                    "_response_conversation": conversation},
              {"id": "resp_large", "status": "completed", "output": []})
    expected = {key: entry for key, entry in before.items()
                if not (conversation and key[0] == "a" and entry[2]["conversation"] == conversation)}
    assert store.entries == expected
    assert store.bytes == sum(entry[0] for entry in expected.values())
    assert store.prepare("a", {"conversation": cid, "input": "continue"})["input"][-1]["content"] == "continue"
    assert store.prepare("a", {"previous_response_id": "resp_a", "input": "continue"})["input"][0]["content"] == "keep"
    with pytest.raises(ResponsesError) as error:
        store.prepare("a", {"previous_response_id": "resp_large", "input": "continue"})
    assert error.value.status == 404
