"""Tests for tools/check_device_code.py (no GPU or build needed).

    python3 -m unittest tools.test_check_device_code
"""
import importlib.util
import pathlib
import struct
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_device_code", ROOT / "tools" / "check_device_code.py")
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)


def elf(sections):
    """A 64-bit ELF file with only the named sections: [(name, size)]."""
    names = b"\0" + b"".join(n.encode() + b"\0" for n, _ in sections) + b".shstrtab\0"
    at, heads = 1, [bytes(64)]
    for n, size in sections:
        heads.append(struct.pack("<IIQQQQIIQQ", at, 1, 0, 0, 0, size, 0, 0, 1, 0))
        at += len(n) + 1
    heads.append(struct.pack("<IIQQQQIIQQ", at, 3, 0, 0, 64, len(names), 0, 0, 1, 0))
    head = b"\x7fELF" + bytes(36) + struct.pack("<QIHHHHHH", 64 + len(names), 0, 64, 0, 0, 64, len(heads), len(heads) - 1)
    return head + names + b"".join(heads)


class DeviceCodeTest(unittest.TestCase):
    def test_reads_the_kernels_of_a_cubin(self):
        with tempfile.TemporaryDirectory() as t:
            f = pathlib.Path(t) / "x.cubin"
            f.write_bytes(elf([(".text.a_kernel", 1024), (".nv.info", 77), (".text.b_kernel", 2048)]))
            self.assertEqual(dict(cd.text_sections(f)), {"a_kernel": 1024, "b_kernel": 2048})

    def test_limits(self):
        kb = 1024
        self.assertEqual(cd.over_limits({"a.cu.o": {"k": cd.KERNEL_KB * kb}}), [])
        self.assertEqual(len(cd.over_limits({"a.cu.o": {"k": (cd.KERNEL_KB + 1) * kb}})), 1)
        self.assertEqual(cd.over_limits({"p.cu.o": {"x_dm_peer_kernel_y": cd.WINDOW_KERNELS["dm_peer_kernel"] * kb}}), [])
        many = {f"k{i}": 500 * kb for i in range(cd.OBJECT_KB // 500 + 1)}
        said = cd.over_limits({"CMakeFiles/kernels.dir/src/kernels/cuda/a.cu.o": many})
        self.assertEqual(len(said), 1)
        self.assertIn("src/kernels/cuda/a.cu: the file has grown to", said[0])
        self.assertIn(f"the limit for a file is {cd.OBJECT_KB} KB", said[0])
        objects = {f"{i}.cu.o": {"k": cd.KERNEL_KB * kb} for i in range(cd.TOTAL_MB * 1024 // cd.KERNEL_KB + 1)}
        self.assertEqual(len(cd.over_limits(objects)), 1)


if __name__ == "__main__":
    unittest.main()
