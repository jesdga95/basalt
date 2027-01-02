"""The three published forms of a projection edit become steps on the right outputs, and refuse what is not one."""
import json
import pathlib
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import edit_to_gguf  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

MISTRAL = {"arch": "mistral5", "gguf_kv": {"mistral5.layer_pattern": "M-M*E"}}
Q = np.eye(32, 2, dtype=np.float32)


def steps(path: pathlib.Path) -> dict[str, np.ndarray]:
    f = GGUFFile(path)
    raw = path.read_bytes()
    out = {}
    for t in f.tensors:
        at = f.data_start + t.offset
        out[t.name] = np.frombuffer(raw[at:at + 4 * int(np.prod(t.shape))], "<f4").reshape(t.shape[::-1])
    return out


def change(got: dict[str, np.ndarray], name: str) -> np.ndarray:
    return got[f"{name}.output.lora_b"] @ got[f"{name}.output.lora_a"]


def test_npz_with_blocks(tmp_path):
    np.savez(tmp_path / "e.npz", Q=Q[:, :1], blocks=[0, 1, 2], kinds=["ffn", "mix", "ffn"], scales=np.float32([0.5, 0, 1.5]))
    assert edit_to_gguf.convert(tmp_path / "e.npz", MISTRAL, tmp_path / "e.gguf") == 3
    got = steps(tmp_path / "e.gguf")
    assert {n.split(".output")[0] for n in got} == {"blk.0.ffn_down", "blk.2.ffn_down_shexp", "blk.2.ffn_latent_up"}
    np.testing.assert_allclose(change(got, "blk.2.ffn_latent_up"), -1.5 * Q[:, :1] @ Q[:, :1].T)


def test_npz_with_a_row_a_layer(tmp_path):
    np.savez(tmp_path / "e.npz", Q=Q, scales=np.float32([[0.5, 0], [0, 2]]))
    deepseek = {"arch": "deepseek41", "gguf_kv": {"deepseek41.block_count": 2}}
    assert edit_to_gguf.convert(tmp_path / "e.npz", deepseek, tmp_path / "e.gguf") == 2
    got = steps(tmp_path / "e.gguf")
    np.testing.assert_allclose(change(got, "blk.0.attn_output_b"), -0.5 * Q @ Q.T)
    np.testing.assert_allclose(change(got, "blk.1.ffn_down_shexp"), -2 * Q @ Q.T)


def test_glm5next_dense_and_shared(tmp_path):
    np.savez(tmp_path / "g.npz", Q=Q, scales=np.float32([[0.5, 1.0], [0, 2.0]]))
    glm = {"arch": "glm5next", "geometry": {"block_count": 3, "nextn_predict_layers": 1,
                                            "leading_dense_block_count": 1, "expert_shared_count": 1}}
    assert edit_to_gguf.convert(tmp_path / "g.npz", glm, tmp_path / "g.gguf") == 3
    got = steps(tmp_path / "g.gguf")
    assert {n.split(".output")[0] for n in got} == {"blk.0.attn_output", "blk.0.ffn_down", "blk.1.ffn_down_shexp"}
    np.testing.assert_allclose(change(got, "blk.0.ffn_down"), -1.0 * Q @ Q.T)
    np.testing.assert_allclose(change(got, "blk.1.ffn_down_shexp"), -2.0 * Q @ Q.T)


def test_safetensors_by_layer(tmp_path):
    parts = {"B.1": Q, "s.1": np.float32([1, 2])}
    head, body = {}, b""
    for name, a in parts.items():
        head[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [len(body), len(body) + a.nbytes]}
        body += a.tobytes()
    text = json.dumps(head).encode()
    (tmp_path / "e.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + body)
    assert edit_to_gguf.convert(tmp_path / "e.safetensors", MISTRAL, tmp_path / "e.gguf") == 1   # layer 1 is a mixer alone
    np.testing.assert_allclose(change(steps(tmp_path / "e.gguf"), "blk.1.attn_output"), -Q @ np.diag([1, 2]) @ Q.T)


def test_refusals(tmp_path):
    np.savez(tmp_path / "skew.npz", Q=Q + 1, blocks=[0], kinds=["ffn"], scales=np.float32([1]))
    with pytest.raises(SystemExit, match="not orthonormal"):
        edit_to_gguf.convert(tmp_path / "skew.npz", MISTRAL, tmp_path / "e.gguf")
    np.savez(tmp_path / "far.npz", Q=Q, blocks=[3], kinds=["ffn"], scales=np.float32([1]))
    with pytest.raises(SystemExit, match="layer 3"):
        edit_to_gguf.convert(tmp_path / "far.npz", MISTRAL, tmp_path / "e.gguf")
    with pytest.raises(SystemExit, match="takes no such edit"):
        edit_to_gguf.convert(tmp_path / "far.npz", {"arch": "ernie55"}, tmp_path / "e.gguf")
