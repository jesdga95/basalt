"""Token and logit comparisons using tiny fixtures and a scripted engine."""
import json
import math
import sys
from unittest.mock import Mock

import pytest

from tools import adapter_check as adapter
from tools import gpu_identity as gpu


@pytest.mark.parametrize("a, b, distance", [
    ({2: 1}, {2: 1}, 0), ({1: 1}, {2: 1}, 1), ({1: .5, 2: .5}, {1: .75, 3: .25}, .5),
])
def test_total_variation_includes_missing_tokens(a, b, distance):
    assert adapter.apart(a, b) == adapter.apart(b, a) == distance


@pytest.mark.parametrize("name, expected", [("", "1,2"), ("fine", "adapter=fine 1,2")])
def test_adapter_reads_top_probabilities(name, expected):
    engine = Mock()
    engine.read.side_effect = [f"P 2 0 2:{math.log(.75)} 1:{math.log(.25)}", "T 2", "DONE"]
    assert adapter.request(name, "1,2") == expected
    (token, probabilities), = adapter.likeliest(engine, name, "1,2", 1)
    assert token == 2
    assert probabilities == pytest.approx({1: .25, 2: .75})
    engine.send.assert_called_once_with(f"GEN 1 logprobs=20 {expected}")


@pytest.mark.parametrize("mode, status", [("same", 0), ("different", 1), ("error", 2)])
@pytest.mark.parametrize("slots, slot_args", [(1, []), (2, ["--max-running", "2"])])
def test_adapter_mixed_batch_verdict(monkeypatch, tmp_path, mode, status, slots, slot_args):
    monkeypatch.setattr(sys, "argv", ["check", "engine", "--model", "pack", "--adapter", "fine=file,scale=2",
                                     "--slots", str(slots), "--tokens", "1", "--fixtures", str(tmp_path),
                                     "--log", str(tmp_path / "log"), "--", "--kv", "fp8"])
    monkeypatch.setattr(adapter, "PROMPTS", ["prose"])
    monkeypatch.setattr(adapter, "fixture_ids", lambda directory, name: "1,2")
    engine = Mock()
    lines = ["P 1 0 1:0", "DONE"] * 13
    if slots == 1 and mode == "different":
        lines[4] = "P 2 0 2:0"  # first plain replay after switching adapters
    engine.read.side_effect = ["ERR failed"] if slots == 1 and mode == "error" else lines
    create = Mock(return_value=engine)
    monkeypatch.setattr(adapter, "Engine", create)

    def run(engine, requests, tokens):
        assert slots > 1
        if mode == "error":
            raise RuntimeError("failed")
        assert tokens == 1
        rows = {i: [4 if text.startswith("adapter=") else 3] for i, text in requests}
        if len(rows) == 2 and mode == "different":
            rows[1] = [5]
        return rows, {}

    monkeypatch.setattr(adapter, "run_slots", run)
    assert adapter.main() == status
    create.assert_called_once_with(["engine", "--model", "pack", "--serve", *slot_args,
                                    "--prompt-cache", "0", "--kv", "fp8", "--adapter", "file,scale=2,name=fine"],
                                   tmp_path / "log")
    engine.stop.assert_called_once_with()


def adapter_run(monkeypatch, tmp_path, replies, top, spec="file"):
    monkeypatch.setattr(sys, "argv", ["check", "engine", "--model", "pack", "--adapter", f"fine={spec}", "--slots", "2",
                                     "--tokens", "10", "--fixtures", str(tmp_path), "--log", str(tmp_path / "log")])
    monkeypatch.setattr(adapter, "fixture_ids", lambda directory, name: "1,2")
    monkeypatch.setattr(adapter, "Engine", Mock())
    monkeypatch.setattr(adapter, "run_slots", lambda engine, requests, tokens: (replies(requests), {}))
    monkeypatch.setattr(adapter, "likeliest", lambda engine, name, ids, tokens: [(1, top(name, tokens))] * tokens)
    return adapter.main()


def test_adapter_meets_itself_in_one_batch(monkeypatch, tmp_path):
    def replies(requests):   # a fault that only two adapted requests side by side show
        both = sum(text.startswith("adapter=") for _, text in requests) > 1
        return {i: [5 if both and i else 3] for i, _ in requests}

    assert adapter_run(monkeypatch, tmp_path, replies, lambda name, tokens: {1: 1.0}) == 1


@pytest.mark.parametrize("plain, adapted, status", [(0, .019, 0), (0, .021, 1), (.01, .049, 0), (.01, .051, 1)])
def test_adapter_prompt_figure_against_the_plain_one(monkeypatch, tmp_path, plain, adapted, status):
    def top(name, tokens):   # the prompt path (one token) against the decode windows
        gap = (adapted if name else plain) if tokens == 1 else 0
        return {1: 1 - gap, 2: gap}

    assert adapter_run(monkeypatch, tmp_path, lambda requests: {i: [3] for i, _ in requests}, top) == status


def test_adapter_decode_only_prompt_figure_does_not_count(monkeypatch, tmp_path):
    def top(name, tokens):
        return {2: 1.0} if name and tokens == 1 else {1: 1.0}

    def replies(requests):
        return {i: [3] for i, _ in requests}

    assert adapter_run(monkeypatch, tmp_path, replies, top, "file,decode-only=1") == 0


def test_accepted_logit_rows_keep_position_and_order(tmp_path):
    path = tmp_path / "log"
    path.write_text("info\nLH 0 13 aa\nLH 1 14\nLH 1 4 00ab\nLH 1 5 f extra\n")
    assert gpu.logit_rows(path) == [("13", "aa"), ("4", "00ab")]


@pytest.mark.parametrize("mode, status", [
    ("same", 0), ("token", 1), ("hash", 1), ("missing", 1), ("short", 1), ("error", 2),
])
def test_gpu_identity_checks_tokens_and_hashes(monkeypatch, tmp_path, mode, status):
    output = tmp_path / "ids.json"
    (tmp_path / "sample.ids").write_text("1 2\n3")
    monkeypatch.setattr(sys, "argv", ["check", "candidate", "--model", "pack", "--fixtures", str(tmp_path),
                                     "--ref-engine", "base", "--ref-flags", "--gpu 2", "--mode-flags", "--gpu 1,2",
                                     "--prompts", "sample", "--tokens", "2", "--logits", "--out", str(output),
                                     "--", "--kv", "fp8"])
    monkeypatch.setattr(gpu.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    calls = []

    def run(label, engine, args, prompts, tokens, logs):
        assert prompts == ["1,2,3"] and tokens == 2
        assert args[:2] == ["--model", "pack"]
        assert args[-6:-2] == ["--kv", "fp8", "--exp", "concur9_logit_hash=1"]
        calls.append((label, engine, args[-2:]))
        kind = mode if label == "mode" else "same"
        log = {"missing": "", "hash": "LH 0 3 a\nLH 0 4 c\n", "short": "LH 0 3 a\n"}.get(kind)
        (logs / f"{label}.err").write_text("LH 0 3 a\nLH 0 4 b\n" if log is None else log)
        if kind == "error":
            return None
        return [[4, 6 if kind == "token" else 5]]

    monkeypatch.setattr(gpu, "run", run)
    assert gpu.main() == status
    assert calls == [("ref", "base", ["--gpu", "2"]), ("mode", "candidate", ["--gpu", "1,2"])]
    if status != 2:
        assert json.loads(output.read_text()) == {"prompts": ["sample"], "ref": [[4, 5]],
                                                  "mode": [[4, 6 if mode == "token" else 5]]}
