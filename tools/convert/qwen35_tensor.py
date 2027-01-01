"""Tensor layout and rounding shared by the Qwen 3.5 target and drafter."""
import numpy as np

ARCH = "qwen35"
TYPE_ID = {"F32": 0, "F16": 1, "Q8_0": 8, "BF16": 30, "NVFP4": 40, "F8_E4M3": 44, "NVFP4_PLANES": 45}
ROWS_PER_JOB = 1 << 22


class Tensor:
    def __init__(self, name, form, src, how, ne):
        self.name, self.form, self.src, self.how, self.ne = name, form, src, how, ne
        self.type_name = {"Q8": "Q8_0", "FP4": "NVFP4_PLANES", "FP4Q": "NVFP4_PLANES", "F8": "F8_E4M3", "F8Q": "F8_E4M3"}.get(form, form)
        self.type_id = TYPE_ID[self.type_name]
        self.packed = False      # an NVFP4 source (codes, weight_scale and a tensor scale beside them)

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "BF16": 2 * n, "Q8_0": n // 32 * 34, "NVFP4_PLANES": n // 64 * 36, "F8_E4M3": n}[self.type_name]


def bf16_round(x: np.ndarray) -> np.ndarray:
    """float64 values -> BF16 bits, to nearest with ties to even, rounded once (no subnormals: rows of weights)."""
    m, e = np.frexp(x)
    y = np.ldexp(np.round(m * 256.0), e - 8).astype(np.float32)   # 8 significant bits: exact in float32
    return (y.view(np.uint32) >> 16).astype("<u2")
