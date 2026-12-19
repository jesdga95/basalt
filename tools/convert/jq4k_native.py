"""Compiled, bit-exact plain-path JQ4_K quantizer (see jq4k.c).  Returns None from load() if it cannot be built."""
import ctypes, os, pathlib, subprocess, tempfile
import numpy as np

_HERE = pathlib.Path(__file__).parent
_fn = None


def load():
    global _fn
    if _fn is not None:
        return _fn
    if os.environ.get("JQ4K_NATIVE", "1") == "0":
        return None
    src, so = _HERE / "jq4k.c", _HERE / "libjq4k.so"
    try:
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            with tempfile.TemporaryDirectory(dir=str(so.parent)) as td:   # same filesystem: the replace below is atomic
                tmp = pathlib.Path(td) / "libjq4k.so"
                # -ffp-contract=off / no -ffast-math are REQUIRED: they keep the float32 results bit-identical to numpy.
                subprocess.run(["gcc", "-O3", "-march=native", "-ffp-contract=off", "-fno-fast-math", "-shared", "-fPIC",
                                str(src), "-o", str(tmp), "-lm"], check=True, capture_output=True)
                tmp.replace(so)
        lib = ctypes.CDLL(str(so))
        lib.jq4k_quantize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.jq4k_quantize.restype = None
    except (OSError, subprocess.SubprocessError, FileNotFoundError):
        return None

    def quantize(x: np.ndarray) -> bytes:
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        n = x.size // 256
        out = np.empty((n, 144), np.uint8)
        lib.jq4k_quantize(x.ctypes.data, out.ctypes.data, n)
        return out.tobytes()
    _fn = quantize
    return _fn
