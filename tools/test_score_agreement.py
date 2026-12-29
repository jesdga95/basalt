"""Comparison commands with small score files and scripted engine responses."""
import io
import json
import math
from pathlib import Path
import struct
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from tools import chunk_window_agreement as chunk
from tools import distribution_agreement as dist
from tools import forced_score_agreement as forced


@pytest.mark.parametrize("read", [dist.read_ids, forced.read_ids])
@pytest.mark.parametrize("text", [" 2,3,\n5,7,\n", "2\t3  5\n7", "2, 3, 5, 7"])
def test_token_files(read, text, tmp_path):
    path = tmp_path / "sample.ids"
    path.write_text(text)
    assert read(path) == [2, 3, 5, 7]


@pytest.fixture
def engine(monkeypatch):
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.stdin = io.StringIO()
    proc.wait.return_value = proc.poll.return_value = 0
    monkeypatch.setattr(dist.subprocess, "Popen", lambda *args, **kw: proc)
    return proc


def test_probability_lines_belong_to_one_token(engine, tmp_path):
    engine.stdout = io.StringIO("init\nREADY\nP 3 -0.5 8:-1.5\nT 3\nT 8\nDONE\n")
    rows = dist.run_one("engine", [], [2, 7], 2, 1, tmp_path / "log")
    assert engine.stdin.getvalue() == "GEN 2 temperature=0 logprobs=1 2,7\nQUIT\n"
    assert rows[0] == {"token": 3, "logprob": -0.5, "alts": {3: -0.5, 8: -1.5}}
    assert rows[1]["token"] == 8 and not rows[1]["alts"] and math.isnan(rows[1]["logprob"])


def test_forced_script_waits_for_each_reply(engine, tmp_path):
    def replies():
        assert engine.stdin.getvalue() == ""
        yield "READY\n"
        for line in ("P 7 -1\n", "T 7\n", "DONE 1\n"):
            assert engine.stdin.getvalue() == "GEN 1 1\n"
            yield line
        assert engine.stdin.getvalue() == "GEN 1 1\nGEN 1 x\n"
        yield "ERR invalid\n"

    engine.stdout = replies()
    got = forced.session("engine", [], tmp_path / "log", ["GEN 1 1", "GEN 1 x"])
    assert got == ["T 7", "DONE 1", "ERR invalid"]
    assert engine.stdin.getvalue() == "GEN 1 1\nGEN 1 x\nQUIT\n"


@pytest.mark.parametrize("reply, status, error", [
    ("ERR wrong model\n", 0, "wrong model"), ("READY\n", 0, "before DONE"), ("DONE\n", 4, "status 4"),
])
def test_chunk_session_requires_complete_success(engine, tmp_path, reply, status, error):
    engine.stdout = io.StringIO(reply)
    engine.wait.return_value = engine.returncode = status
    with pytest.raises(RuntimeError, match=error):
        chunk.session("engine", [], tmp_path / "log", ["GEN 1 1"])


def test_full_vocabulary_kl_direction_and_row_boundaries():
    win = np.log([[0.5, 0.5], [0.25, 0.75]])
    other = np.log([[0.75, 0.25], [0.25, 0.75]])
    assert chunk.kl(win, other) == pytest.approx([0.75*math.log(3/2) + 0.25*math.log(1/2), 0])
    with pytest.raises(ValueError):
        chunk.kl(win, other[:1])


@pytest.mark.parametrize("damage", [None, "incomplete", "target", "position", "nonfinite"])
def test_chunk_binary_keeps_final_64_rows(monkeypatch, tmp_path, damage):
    ids = [i % 2 for i in range(68)]
    monkeypatch.delenv("CW_KEEP_DIR", raising=False)

    def session(binary, args, path, script):
        assert args[:4] == ["--model", "pack", "--kv", "fp8"]
        assert script == ["GEN 1 temperature=0 score=1 score_top=0 " + ",".join(map(str, ids))]
        records = [struct.pack("=qiff", i, ids[i + 1], -i, -0.25) for i in range(1, 67)]
        if damage == "incomplete":
            records[-1] = records[-1][:-1]
        elif damage:
            records[-1] = struct.pack("=qiff", 65 if damage == "position" else 66,
                                      0 if damage == "target" else 1, math.nan if damage == "nonfinite" else -66, -0.25)
        Path(args[-1]).write_bytes(b"".join(records))

    monkeypatch.setattr(chunk, "session", session)
    if damage:
        with pytest.raises(ValueError):
            chunk.score_stream("engine", "pack", ids, 1, tmp_path, "win", ["--kv", "fp8"])
    else:
        lp = chunk.score_stream("engine", "pack", ids, 1, tmp_path, "win", ["--kv", "fp8"])
        np.testing.assert_array_equal(lp, [[-i, -0.25] for i in range(3, 67)])


def test_chunk_cli_finds_worst_position_and_uses_target_column(monkeypatch, tmp_path):
    prompt, output = tmp_path / "prompt", tmp_path / "scores.json"
    prompt.write_text(",".join(["1"] * 70))
    monkeypatch.setattr(sys, "argv", ["chunk", "engine", "--model", "pack", "--texts", str(prompt),
                                     "--engine-args", "--kv fp8", "--out", str(output)])
    starts = []

    def score(binary, model, ids, start, scratch, tag, args):
        assert (binary, model, ids, args) == ("engine", "pack", [1]*70, ["--kv", "fp8"])
        starts.append(start)
        probs = np.tile([0.25, 0.75], (64, 1))
        if tag == "chunk":
            probs[2] = [0.75, 0.25]
        return np.log(probs)

    monkeypatch.setattr(chunk, "score_stream", score)
    assert chunk.main() == 0
    assert starts == [1, 5]
    row, = json.loads(output.read_text())
    assert (row["positions"], row["tokens"], row["worst_pos"]) == (64, 70, 7)
    assert row["worst_kl"] == pytest.approx(math.log(3)/2)
    assert row["mean_kl"] == pytest.approx(math.log(3)/128)
    assert row["top1_agreement_pct"] == 100 * 63/64
    assert row["mean_nll_diff"] == pytest.approx(math.log(3)/64)


def test_distribution_cli_reports_first_flip(monkeypatch, tmp_path, capsys):
    prompt = tmp_path / "prompt"
    prompt.write_text("1 2")
    monkeypatch.setattr(sys, "argv", ["dist", "ref", "new", "--model", "pack", "--tokens-file", str(prompt),
                                     "--tokens", "2", "--top", "2", "--", "--kv", "fp8"])

    def rows(binary, args, ids, tokens, top, log):
        assert (args, ids, tokens, top) == (["--model", "pack", "--kv", "fp8"], [1, 2], 2, 2)
        def pick(t):
            return {"token": t, "logprob": math.log(0.75), "alts": {t: math.log(0.75), 1-t: math.log(0.25)}}
        return [pick(1), pick(int(binary == "ref"))]

    monkeypatch.setattr(dist, "run_one", rows)
    assert dist.main() == 0
    out = capsys.readouterr().out
    assert "step 1 (ref token 1, new token 0)" in out
    assert "1/2 (50.0%)" in out
    assert f"mean {math.log(3)/4:.4g}, max {math.log(3)/2:.4g}" in out


@pytest.mark.parametrize("delta, verdict", [(0.03125, "OK"), (0.0625, "SUSPECT"), (1, "CORRUPTION")])
def test_teacher_forcing_scores_the_same_generated_stream(monkeypatch, tmp_path, capsys, delta, verdict):
    prompt = tmp_path / "prompt"
    prompt.write_text("1 2 3")
    monkeypatch.setattr(sys, "argv", ["forced", "ref", "new", "--model", "pack", "--tokens-file", str(prompt),
                                     "--tokens", "2", "--score-from", "2", "--", "--kv", "fp8"])
    calls = []

    def session(binary, args, path, script):
        calls.append(binary)
        assert args[:4] == ["--model", "pack", "--kv", "fp8"]
        if len(calls) == 1:
            assert script == ["GEN 2 temperature=0 1,2,3"]
            return ["T 7", "T 8", "DONE"]
        assert script == ["GEN 1 temperature=0 score=2 score_top=256 1,2,3,7,8"]
        nll = 1 + (delta if binary == "new" else 0)
        Path(args[-1]).write_text(f"2\t7\t{nll}\t0\t7:{-nll}\n3\t8\t1\t0\t8:-1\n")
        return ["DONE"]

    monkeypatch.setattr(forced, "session", session)
    assert forced.main() == 0
    assert calls == ["new", "ref", "new"]
    out = capsys.readouterr().out
    assert "at position 2" in out and "the verdict: " + verdict in out
