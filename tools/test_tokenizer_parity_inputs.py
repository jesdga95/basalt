"""Check the Python side of the tokenizer parity fixture, including UTF-8 byte offsets."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def parity(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "tests/program/tokenizer_parity.py"
    spec = importlib.util.spec_from_file_location("tokenizer_parity", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def vocab(tmp_path):
    files = {"vocab.json": {"ab": 2, "b": 1, "<tag>": 3, "a": 0},
             "token_type.json": [1, 1, 1, 3], "tokenizer.json": {}}
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("a b", encoding="utf-8")
    return tmp_path


def test_reference_uses_ids_instead_of_json_order(parity, vocab):
    tk = parity.load_reference(vocab)
    assert tk.encode("abab") == [2, 2]
    assert tk.encode("ab<tag>b", parse_special=True) == [2, 3, 1]
    assert tk.encode("ab", cuts=[1]) == [0, 1]


def test_unicode_corpus_records_literal_spans_and_extra_files(parity, vocab, tmp_path, monkeypatch):
    text = "café\n雪"
    path = tmp_path / "extra.txt"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(parity, "ROOT", tmp_path)
    cases = parity.corpus(parity.load_reference(vocab), [str(path)])
    assert ("lit_<tag>_plain", "x<tag>y", True, [(1, 6)], []) in cases
    assert ("big_extra.txt", text, True, [], []) in cases


def test_binary_case_uses_byte_counts_and_byte_positions(parity, vocab, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["parity", "exe", str(vocab), "--big", "more.txt"])

    def corpus(tk, big):
        assert big == ["more.txt"]
        return [("two words", "é雪a", True, [(1, 2)], [1, 2])]

    def run(command):
        assert command[:2] == ["exe", str(vocab)]
        expected = "CASE two_words 1 6 2 1\né雪a\n2:5\n2,5\n11,12\n"
        assert Path(command[2]).read_bytes() == expected.encode()
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(parity, "corpus", corpus)
    monkeypatch.setattr(parity, "load_reference", lambda path: SimpleNamespace(encode=lambda *a, **kw: [11, 12]))
    monkeypatch.setattr(parity.subprocess, "run", run)
    assert parity.main() == 7
