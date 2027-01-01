"""Small analytic distributions for the sampler parity reference."""
import math
import sys
from types import SimpleNamespace

import pytest

from tools import koboldcpp_sampler_reference as sampler


@pytest.mark.parametrize("offset", [-10000, 0, 10000])
def test_softmax_is_shift_invariant_and_sorts_in_place(offset):
    candidates = [(1, offset), (0, offset + math.log(3))]
    probs, ordered = sampler.softmax(candidates, False)
    assert ordered and [token for token, _ in candidates] == [0, 1]
    assert probs == pytest.approx([0.75, 0.25])


@pytest.mark.parametrize("settings, expected", [
    ({}, [0.1, 0.6, 0.3]),
    (dict(top_k=0), [0.1, 0.6, 0.3]),
    (dict(top_k=1), [0, 1, 0]),
    (dict(top_k=2), [0, 2/3, 1/3]),
    (dict(top_p=0.75), [0, 2/3, 1/3]),
    (dict(min_p=0.2), [0, 2/3, 1/3]),
    (dict(top_a=0.9), [0, 1, 0]),
    (dict(top_a=0.5), [0, 2/3, 1/3]),
    (dict(xtc_prob=1, xtc_thresh=0.2), [0.25, 0, 0.75]),
    (dict(temperature=0), [0, 1, 0]),
    (dict(temperature=0.5), [1/46, 36/46, 9/46]),
    # Top-k renormalises first, so the leading token alone clears 0.65.
    (dict(top_k=2, top_p=0.65), [0, 1, 0]),
])
def test_chain_restores_original_token_order(settings, expected):
    case = sampler.Case("1:6:3 odds", [0, math.log(6), math.log(3)], **settings)
    assert sampler.reference(case) == pytest.approx(expected, abs=1e-14)


def test_mass_boundaries_and_ties():
    row = [(i, 0.) for i in range(4)]
    assert sampler.top_k(row, 2) == row[:2]
    assert sampler.top_p(row, 0.5, True) == (row[:2], True)
    assert sampler.typical(row, 0.5, True) == (row[:3], False)
    assert sampler.min_p(row, 1, False) == (row, False)
    assert sampler.top_a(row, 1, True) == (row, True)
    assert sampler.xtc(row, 0.25, False, True) == (row, True)


def test_uniform_second_differences_and_flat_tail():
    flat = [(i, 1.) for i in range(6)]
    # Four equal curvature weights. The third is the first past 0.6.
    assert sampler.tail_free(flat, 0.6, True) == (flat[:2], True)
    assert sampler.tail_free(flat, 1, True) == (flat, True)


def test_logit_scaling_and_smoothing():
    row = [(1, 4.), (2, 2.), (3, 0.)]
    assert sampler.smooth(row, 0.5, 1) == [(1, 4.), (2, 2.), (3, -4.)]
    assert sampler.smooth(row, 0.5, 3) == [(1, 4.), (2, 0.), (3, -28.)]
    assert sampler.temperature(row, 2, 0.5, 1) == [(1, 2.), (2, 1.5), (3, 0.)]
    # Equal logits have maximum entropy, so temperature is the upper bound.
    assert sampler.entropy_temp([(0, 3.), (1, 3.)], 0.5, 1.5, 2, 0, 1) == [(0, 2.), (1, 2.)]


def test_seed_controls_logits_across_comparable_cases():
    a, b, c = (sampler.cases_for(seed) for seed in (7, 7, 8))
    assert [case.logits for case in a] == [case.logits for case in b]
    assert a[0].logits != c[0].logits
    assert a[0].logits == a[1].logits and a[0].line() != a[1].line()


@pytest.mark.parametrize("stdout, status", [("0.25 0.75\n", 0), ("", 0), ("0.25 0.75\n", 1)])
def test_parity_protocol(monkeypatch, stdout, status):
    def run(cmd, input, **kwargs):
        assert cmd == ["sampler", "--dist"]
        header, logits = input.splitlines()
        assert list(map(float, header.split())) == [2, 2, 1, 0, 1, 0, 0, 0, 0, 0.1, 0, 0, 1, 0, 1, -1]
        assert list(map(float, logits.split())) == [0., 1.]
        return SimpleNamespace(stdout=stdout, stderr="", returncode=status)

    monkeypatch.setattr(sampler.subprocess, "run", run)
    cases = [sampler.Case("pair", [0., 1.], top_k=2)]
    if status or not stdout:
        with pytest.raises(SystemExit):
            sampler.engine_dists("sampler", cases)
    else:
        assert sampler.engine_dists("sampler", cases) == [[0.25, 0.75]]


@pytest.mark.parametrize("tolerance, status", [("0.01", 1), ("0.05", 0)])
def test_per_token_tolerance(monkeypatch, tolerance, status):
    def cases(seed):
        assert seed == 42
        return [sampler.Case("pair", [0., 0.])]

    monkeypatch.setattr(sys, "argv", ["compare", "sampler", "--seed", "42", "--tolerance", tolerance])
    monkeypatch.setattr(sampler, "cases_for", cases)
    monkeypatch.setattr(sampler, "engine_dists", lambda exe, cases: [[0.46875, 0.53125]])
    assert sampler.main() == status
