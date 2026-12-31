"""Source integration guards; native numerical coverage is in dense_runtime_test.cpp.

These guards do not claim to execute Session or the loader.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "src/models/hy4flash"


def test_q8_head_is_not_requantized():
    text = (MODEL / "model.cpp").read_text()
    assert 'const bool head_q8 = name == "output.weight" && t.type == kTypeBF16;' in text
    assert "dense::output_bytes(t.type, t.shape[0], t.shape[1], t.bytes)" in text


def test_memory_plan_validates_embedding_and_head_layout():
    text = (MODEL / "memory_plan.cpp").read_text()
    assert "dense::embedding_row_bytes(t.type, g.n_embd)" in text
    assert "dense::output_bytes(t.type, t.shape[0], t.shape[1], t.bytes)" in text


def test_non_q8_heads_use_native_dispatch():
    text = (MODEL / "session_ops.cpp").read_text()
    assert "if (w->type == 8)" in text
    assert "dense::heads_mmvq(w->type, w->ptr" in text


def test_dense_matrix_admission_checks_native_codec_and_bytes():
    text = (MODEL / "model.cpp").read_text()
    assert "kernels::native_mmvq_supported(t.type)" in text
    assert "kernels::native_mmvq_weight_bytes(t.type, (int) t.shape[0], (int) rows) != t.bytes" in text
