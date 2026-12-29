"""Local fixtures for the workload and long-prompt commands."""
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import loan_return_harness as loans
from tools import mistral5_long_gate as long_gate
from tools import serve_soak as soak


@pytest.mark.parametrize("tokens", [0, 1, 7, 30, 128])
def test_seeded_prompt_stops_at_first_word_past_the_budget(tokens):
    text = loans.prompt_text(tokens, seed=0)
    assert text == loans.prompt_text(tokens, seed=0)
    if tokens:
        assert text != loans.prompt_text(tokens, seed=1)
        assert len(text) + 1 >= 4*tokens
        assert len(text.rpartition(" ")[0]) + 1 < 4*tokens
    else:
        assert text == ""


def test_concurrent_workload_keeps_measured_request_separate():
    server = SimpleNamespace(chat=lambda prompt, gen, seed, timeout: (prompt, gen, seed))
    results, threads = loans.run_workload(server, 8, 16, 4, 2, stagger_s=0)
    for thread in threads:
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert results == {"measured": (8, 2, 7), "bg0": (16, 4, 100),
                       "bg1": (16, 4, 101), "bg2": (16, 4, 102)}


@pytest.mark.parametrize("mode", ["failure", "latency", "sustained", "queue", "beside"])
def test_workload_dispatch(monkeypatch, tmp_path, mode):
    target = Mock(return_value=7)
    for name in ("failure", "latency", "sustained", "queue", "beside"):
        monkeypatch.setattr(loans, "mode_" + name, target if name == mode else lambda args: pytest.fail("wrong mode"))
    monkeypatch.setattr(sys, "argv", ["workload", mode, "--bin", "engine", "--model", "pack", "--gpu", "2",
                                     "--stops", "3", "--reads", "5", "--prompt-tokens", "8", "--concurrency", "3",
                                     "--expert-cache", "4", "--label", "small", "--workdir", str(tmp_path)])
    assert loans.main() == 7
    assert vars(target.call_args.args[0]) == dict(mode=mode, bin="engine", model="pack", gpu=2, reads=5, stops=3,
                                                 prompt_tokens=8, concurrency=3, expert_cache=4,
                                                 label="small", workdir=str(tmp_path))


def test_filler_is_repeatable_and_numbered():
    lines = long_gate.filler(100, 12)
    assert len(lines) > 1 and lines == long_gate.filler(100, 12)
    assert lines != long_gate.filler(100, 13)
    assert all(line.startswith(f"Log {i}: ") and line.endswith("\n") for i, line in enumerate(lines))


@pytest.mark.parametrize("miss", [False, True])
def test_long_prompt_request_depths_and_verdict(monkeypatch, miss):
    positions = []
    times = iter(range(6))
    monkeypatch.setattr(long_gate, "time", SimpleNamespace(time=lambda: next(times)))
    monkeypatch.setattr(long_gate, "filler", lambda tokens, seed: ["log\n"]*4)

    def response(request, timeout):
        assert request.full_url == "http://example.test/v1/chat/completions" and timeout == 10
        body = json.loads(request.data)
        assert body["temperature"] == 0
        lines = body["messages"][0]["content"].splitlines()
        note, = [line for line in lines if line.startswith("NOTE:")]
        positions.append(lines.index(note))
        answer = note.split(" is ")[1].split(".")[0]
        if miss and len(positions) == 2:
            answer = None
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": answer}}],
                                      "usage": {"prompt_tokens": 12}}).encode())

    monkeypatch.setattr(long_gate.urllib.request, "urlopen", response)
    monkeypatch.setattr(sys, "argv", ["gate", "--base", "http://example.test", "--depths", "0,0.5,1",
                                     "--tokens", "100", "--timeout", "10"])
    with pytest.raises(SystemExit) as error:
        long_gate.main()
    assert positions == [0, 2, 4]
    assert error.value.code == int(miss)


def test_token_rate_uses_chunk_arrivals_across_requests():
    a = soak.Req("openai", "a")
    b = soak.Req("anthropic", "b")
    a.chunks, a.tokens = [10, 11, 12], 6
    b.chunks, b.tokens = [11, 14], 8
    assert soak.series([a, b], 10, 16, 2) == [4, 1, 2]


@pytest.mark.parametrize("kind, path, lines", [
    ("openai", "/v1/chat/completions", ['{"choices":[{"delta":{"content":"hi"}}]}',
                                         '{"usage":{"completion_tokens":3}}', "[DONE]"]),
    ("anthropic", "/v1/messages", ['{"type":"content_block_delta","delta":{"thinking":"hi"}}',
                                    '{"type":"message_delta","usage":{"output_tokens":3}}',
                                    '{"type":"message_stop"}']),
])
@pytest.mark.parametrize("finish", ["normal", "cancel", "truncated"])
def test_stream_distinguishes_usage_from_chunk_count(monkeypatch, kind, path, lines, finish):
    conn = Mock()
    response = io.BytesIO(b"".join(f"data: {s}\n".encode() for s in (lines[:-1] if finish == "truncated" else lines)))
    response.status = 200
    conn.getresponse.return_value = response
    monkeypatch.setattr(soak.http.client, "HTTPConnection", lambda *args, **kwargs: conn)
    monkeypatch.setattr(soak, "_SERVED", {"http://example.test": "model"})
    req = soak.Req(kind, "sample")
    soak.stream("http://example.test", req, "hello", 7, cancel_after=1 if finish == "cancel" else None)
    assert conn.request.call_args.args[:2] == ("POST", path)
    assert req.done and len(req.chunks) == 1
    assert req.tokens == (1 if finish == "cancel" else 3)
    assert req.cancelled == (finish == "cancel")
    assert soak.is_bad(req) == (finish == "truncated")
    conn.close.assert_called_once_with()
