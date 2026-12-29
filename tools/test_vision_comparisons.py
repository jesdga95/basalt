"""Vision parity checks on hand-computed patch rows, with no model pack."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools import mistral5_vision_gate as gate
from tools import museglimmer_video_pool_check as pool
from tools import museglimmer_vision_parity as parity


def test_bf16_ties_include_sign_and_exponent_carry():
    # Between 1 and 2, a BF16 step is 1/128. Midpoints round to the even neighbour.
    x = np.array([1, 1 + 1/256, 1 + 3/256, 2 - 1/256], np.float32)
    expected = np.array([1, 1, 1 + 2/128, 2], np.float32)
    np.testing.assert_array_equal(pool.bf16(np.stack([x, -x])), np.stack([expected, -expected]))


def test_shuffle_keeps_channels_together_within_each_patch():
    grid = np.arange(16).reshape(2, 4, 2)
    rows = np.array([[0, 2, 8, 10, 1, 3, 9, 11], [4, 6, 12, 14, 5, 7, 13, 15]])
    np.testing.assert_array_equal(pool.shuffle(grid), rows)
    np.testing.assert_array_equal(pool.unshuffle(rows, 2, 4, 2), grid)


@pytest.mark.parametrize("steps, status", [(0, 0), (2, 0), (3, 1)])
def test_video_pool_checks_each_frame_group_and_rounding_allowance(monkeypatch, tmp_path, steps, status):
    np.save(tmp_path / "clip.grid.npy", [2, 4, 4, 2])
    pre = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.save(tmp_path / "clip.prepool.npy", np.vstack([pre, -pre]))
    pooled = np.array([1.5, 5.5, 9.5, 13.5], np.float32)
    got = np.stack([pooled, -pooled])
    got[1, 0] += steps / 64   # largest of 0, 1, 2, 3 has a BF16 step of 1/64
    np.save(tmp_path / "clip.shuffled.npy", got)
    monkeypatch.setattr(sys, "argv", ["video", str(tmp_path), "clip"])
    assert pool.main() == status


def test_row_cosine_preserves_opposite_and_orthogonal_directions():
    a = np.tile([3., 4.], (3, 1))
    b = np.array([[6., 8.], [-4., 3.], [-3., -4.]])
    np.testing.assert_allclose(parity.cos_rows(a, b), [1, 0, -1])


@pytest.mark.parametrize("change, status", [
    ("none", 0), ("pixels", 1), ("fp32", 0), ("fp32_low", 1), ("mx8", 1), ("both", 1),
])
def test_encoder_gates_require_exact_pixels_and_two_mean_cosines(monkeypatch, tmp_path, change, status):
    ref = tmp_path / "ref"
    ref.mkdir()
    np.save(tmp_path / "image.pixels.npy", [[1, 2]])
    np.save(ref / "image.pixels.npy", [1, 3 if change == "pixels" else 2])
    np.save(tmp_path / "image.rows.npy", [[1., 0.]])
    # A cosine of 0.94 clears only the FP32 threshold of 0.93.
    for kind, suffix in [("fp32", "rows"), ("mx8", "rows_mx8")]:
        cos = 0.94 if change == kind else 1.0
        if change == "both" or change == f"{kind}_low":
            cos = 0.9
        np.save(ref / f"image.{suffix}.npy", [[cos, np.sqrt(1 - cos*cos)]])
    monkeypatch.setattr(sys, "argv", ["vision", str(tmp_path), str(ref), "image"])
    assert parity.main() == status


def test_picture_data_uri(tmp_path):
    (tmp_path / "sample.png").write_bytes(b"abc")
    assert gate.url(tmp_path / "sample.png") == "data:image/png;base64,YWJj"
    assert gate.picture(tmp_path, "sample.png") == {
        "type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}


def test_text_speed_uses_median_after_warmup(monkeypatch):
    times = iter([0, 1, 3, 4, 14, 15, 19])   # warm-up, then 2, 10 and 4 seconds
    monkeypatch.setattr(gate, "time", SimpleNamespace(time=lambda: next(times)))
    monkeypatch.setattr(gate, "post", lambda *args: {"usage": {"completion_tokens": 40}})
    assert gate.text_speed("test", warm=1, runs=3) == (40, 10)
