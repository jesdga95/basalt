"""Tests for tools/check_device_code.py (no GPU or build needed).

    python3 -m unittest tools.test_check_device_code
"""
import contextlib
import importlib.util
import io
import pathlib
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_device_code", ROOT / "tools" / "check_device_code.py")
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)


def elf(sections):
    """A 64-bit ELF file with only the named sections: [(name, size)]."""
    names = b"\0" + b"".join(n.encode() + b"\0" for n, _ in sections) + b".shstrtab\0"
    at, heads = 1, [bytes(64)]
    payload = bytearray()
    for n, size in sections:
        heads.append(struct.pack("<IIQQQQIIQQ", at, 1, 0, 0, 64 + len(names) + len(payload), size, 0, 0, 1, 0))
        payload.extend(bytes(size))
        at += len(n) + 1
    heads.append(struct.pack("<IIQQQQIIQQ", at, 3, 0, 0, 64, len(names), 0, 0, 1, 0))
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    head = struct.pack("<16sHHIQQQIHHHHHH", ident, 2, 190, 1, 0, 0, 64 + len(names) + len(payload),
                       0, 64, 0, 0, 64, len(heads), len(heads) - 1)
    return head + names + payload + b"".join(heads)


class DeviceCodeTest(unittest.TestCase):
    def test_reads_the_kernels_of_a_cubin(self):
        with tempfile.TemporaryDirectory() as t:
            f = pathlib.Path(t) / "x.cubin"
            f.write_bytes(elf([(".text.a_kernel", 1024), (".nv.info", 77), (".text.b_kernel", 2048)]))
            self.assertEqual(dict(cd.text_sections(f)), {"a_kernel": 1024, "b_kernel": 2048})

    def test_extended_section_numbers(self):
        data = bytearray(elf([(".text.k", 24)]))
        off, = struct.unpack_from("<Q", data, 40)
        struct.pack_into("<HH", data, 60, 0, 0xffff)
        struct.pack_into("<QI", data, off + 32, 3, 2)
        with tempfile.TemporaryDirectory() as t:
            f = pathlib.Path(t) / "x.cubin"
            f.write_bytes(data)
            self.assertEqual(list(cd.text_sections(f)), [("k", 24)])

    def test_malformed_cubin(self):
        data = elf([(".text.k", 24)])
        with tempfile.TemporaryDirectory() as t:
            f = pathlib.Path(t) / "x.cubin"
            for bad in (b"bad", data[:64], data[:-1], data.replace(b".shstrtab\0", b".shstrtab!"),
                        data.replace(b"\x7fELF", b"oops"), data.replace(struct.pack("<Q", 24), bytes([255]) * 8)):
                with self.subTest(length=len(bad)):
                    f.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        list(cd.text_sections(f))

    def test_extract(self):
        obj = pathlib.Path("mix.cu.o")

        def extract(cmd, cwd, **kwargs):
            for arch in ("sm_120", "sm_121a"):
                (pathlib.Path(cwd) / f"mix.1.{arch}.cubin").write_bytes(elf([(".text.k", 32)]))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(cd.subprocess, "run", side_effect=extract):
            self.assertEqual(cd.device_code("cuobjdump", obj), ({"k": 64}, {"sm_120", "sm_121a"}))

    def test_no_extracted_cubin(self):
        for rc, msg, expected in ((0, "No ELF file found", "PTX-only"), (1, "bad file", "bad file"),
                                  (255, "does not contain device code", None)):
            result = subprocess.CompletedProcess([], rc, "", msg)
            with self.subTest(msg=msg), mock.patch.object(cd.subprocess, "run", return_value=result):
                if expected:
                    with self.assertRaisesRegex(SystemExit, f"obj.cu.o.*{expected}"):
                        cd.device_code("cuobjdump", "obj.cu.o")
                else:
                    self.assertEqual(cd.device_code("cuobjdump", "obj.cu.o"), ({}, set()))

    def test_build_requires_machine_code(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(cd.sys, "argv", ["check", t]), \
                mock.patch.object(cd.shutil, "which", return_value="cuobjdump"):
            build = pathlib.Path(t)
            (build / "build.ninja").write_text("build host.cu.o: rule\nbuild gpu.cu.o: rule\n  FLAGS = --generate-code=arch=compute_120,code=[sm_120]\n")
            with self.assertRaisesRegex(SystemExit, "no CUDA objects"):
                cd.main()
            (build / "host.cu.o").touch()
            with mock.patch.object(cd, "device_code", return_value=({}, set())):
                with self.assertRaisesRegex(SystemExit, "no machine code"):
                    cd.main()
            (build / "gpu.cu.o").touch()
            with mock.patch.object(cd, "device_code", side_effect=lambda _, obj:
                                   ({"k": 32}, {"sm_120"}) if obj.name == "gpu.cu.o" else ({}, set())), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                cd.main()
            self.assertIn("2 CUDA objects, 1 with code, sm_120", out.getvalue())

    def test_per_object_native_targets(self):
        ninja = """build kernels.dir/src/peer.cu.o: CUDA_COMPILER peer.cu
  DEFINES = -DIGNORE=sm_99
  FLAGS = "--generate-code=arch=compute_121,code=[compute_121,sm_121]" --generate-code=arch=compute_86,code=sm_86
build kernels.dir/src/main.cu.obj: CUDA_COMPILER main.cu
  FLAGS = "--generate-code=arch=compute_121a,code=[sm_121a]"
build kernels.dir/tests/test.cu.o: CUDA_COMPILER test.cu
  FLAGS = --generate-code=arch=compute_80,code=sm_80
"""
        self.assertEqual(cd.cuda_targets(ninja), {"kernels.dir/src/peer.cu.o": {"sm_121", "sm_86"},
                                                 "kernels.dir/src/main.cu.obj": {"sm_121a"}})

    def test_missing_image_cannot_be_supplied_by_another_object(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(cd.sys, "argv", ["check", t]), \
                mock.patch.object(cd.shutil, "which", return_value="cuobjdump"):
            build = pathlib.Path(t)
            flags = "  FLAGS = --generate-code=arch=compute_120,code=[sm_120] --generate-code=arch=compute_86,code=sm_86"
            (build / "build.ninja").write_text(f"build a.cu.o: rule\n{flags}\nbuild b.cu.o: rule\n{flags}\n")
            for obj in ("a.cu.o", "b.cu.o"):
                (build / obj).touch()

            def scan(_, obj):
                return {"k": 32}, {"sm_120"} if obj.name == "a.cu.o" else {"sm_120", "sm_86"}
            with mock.patch.object(cd, "device_code", side_effect=scan):
                with self.assertRaisesRegex(SystemExit, "a.cu.o: missing native images sm_86"):
                    cd.main()

    def test_unrecognized_flags_and_specialized_images(self):
        self.assertIn("FLAGS", cd.coverage_error("a", set(), {"sm_120"}))
        self.assertIn("missing native images sm_120a", cd.coverage_error("a", {"sm_120a"}, {"sm_120"}))
        self.assertIsNone(cd.coverage_error("host", {"sm_120"}, set()))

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
