"""The sidecar's ENC and ENCV lines: a path the encoder would split is quoted with the escapes it reads."""
import io
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve.engine.process_control import _enc_path as engine_path
from serve.engine.vision import Vision, _enc_path


class EncPath(unittest.TestCase):
    def test_a_simple_path_is_unchanged(self):
        self.assertEqual(_enc_path(r"C:\temp\img.png"), r"C:\temp\img.png")

    def test_a_path_with_a_space_is_quoted_and_escaped(self):
        self.assertEqual(_enc_path(r"C:\tmp space\img.png"), r'"C:\\tmp space\\img.png"')
        self.assertEqual(_enc_path(r'C:\tmp "x"\img.png'), r'"C:\\tmp \"x\"\\img.png"')

    def test_both_encoders_keep_their_path_errors(self):
        for fn, label in ((_enc_path, "encoder"), (engine_path, "image encoder")):
            with self.assertRaisesRegex(TypeError, f"^{label} paths must be text$"):
                fn(b"img.png")
            for bad in ("a\nb", "a\rb", "a\0b"):
                with self.assertRaisesRegex(ValueError, f"^{label} paths cannot contain CR, LF or NUL$"):
                    fn(bad)

    def test_enc_writes_the_quoted_fields(self):
        v = Vision.__new__(Vision)
        v.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("OK 7 2 2 5\n"), poll=lambda: None)
        v.stopped = False
        line = v._enc(Path(r"C:\tmp space\img.png"), Path(r"C:\tmp space\out.sve"))
        self.assertEqual(line, "OK 7 2 2 5")
        self.assertEqual(v.proc.stdin.getvalue(),
                         'ENC "C:\\\\tmp space\\\\img.png" "C:\\\\tmp space\\\\out.sve"\n')

    def test_encv_writes_the_quoted_fields(self):
        for words, tail in (("", ""), ("fps=4 max_frames=16", " fps=4 max_frames=16")):
            with self.subTest(words=words):
                v = Vision.__new__(Vision)
                v.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("OK 2 4 8 8 0.5,1.5\n"), poll=lambda: None)
                v.stopped = False
                line = v._encv(Path(r"C:\tmp space\a.vid"), Path(r"C:\tmp space\a.part"), words)
                self.assertEqual(line, "OK 2 4 8 8 0.5,1.5")
                self.assertEqual(v.proc.stdin.getvalue(),
                                 'ENCV "C:\\\\tmp space\\\\a.vid" "C:\\\\tmp space\\\\a.part"' + tail + "\n")


if __name__ == "__main__":
    unittest.main()
