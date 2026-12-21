"""Round trips and the low-rank sum against a dense reference."""
import json

import numpy as np
import pytest

from blend_tjlora import read_tjlora, svd_soup_tjlora
from convert_peft_to_tjlora import convert_peft_dir, write_tjlora


def entry(proj, seed, scale):
    rng = np.random.default_rng(seed)
    return dict(layer=3, proj=proj, in_dim=16, out_dim=12, rank=3, scale=scale,
                A=rng.standard_normal((3, 16)), B=rng.standard_normal((12, 3)))


def delta(e):
    return e["scale"] * (e["B"].astype(np.float64) @ e["A"].astype(np.float64))


@pytest.mark.parametrize("rank", [2, 8])
def test_soup(tmp_path, rank):
    left, right, out = [tmp_path / name for name in ("left", "right", "out")]
    write_tjlora(left, [entry(1, 1, 0), entry(0, 2, -1)])
    write_tjlora(right, [entry(0, 3, 0.5), entry(1, 4, 1)])
    svd_soup_tjlora([left, right], [0.25, -0.5], out, rank)
    for a, b, got in zip(read_tjlora(left), read_tjlora(right), read_tjlora(out)):
        u, s, vt = np.linalg.svd(0.25 * delta(a) - 0.5 * delta(b), full_matrices=False)
        expected = (u[:, :rank] * s[:rank]) @ vt[:rank]
        assert got["rank"] == rank
        np.testing.assert_allclose(delta(got), expected, atol=1e-6, rtol=1e-6)


def test_invalid_entry_preserves_file(tmp_path):
    path = tmp_path / "out"
    write_tjlora(path, [entry(0, 1, 1)])
    original = path.read_bytes()
    with pytest.raises(ValueError, match="duplicate"):
        write_tjlora(path, [entry(0, 1, 1), entry(0, 2, 1)])
    assert path.read_bytes() == original
    path.write_bytes(original[:-1])
    with pytest.raises(ValueError, match="truncated"):
        read_tjlora(path)


def test_peft(tmp_path):
    pytest.importorskip("torch")
    from safetensors.numpy import save_file

    prefix = "base_model.model.layers.3.self_attn.q_proj.lora_"
    e = entry(0, 7, 1)
    save_file({prefix + k + ".weight": e[k] for k in ("A", "B")}, tmp_path / "adapter_model.safetensors")
    cfg = tmp_path / "adapter_config.json"
    cfg.write_text(json.dumps(dict(r=3, lora_alpha=6, use_rslora=True)), encoding="utf-8")
    out = tmp_path / "adapter.tjlora"
    convert_peft_dir(tmp_path, out)
    got, = read_tjlora(out)
    np.testing.assert_allclose(delta(got), delta(e) * (6 / np.sqrt(3)), atol=1e-5)
    cfg.write_text(json.dumps(dict(r=3, lora_alpha=6, use_dora=True)), encoding="utf-8")
    with pytest.raises(ValueError, match="DoRA"):
        convert_peft_dir(tmp_path, out)
