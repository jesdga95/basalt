"""The sidecar's ENC line: a path the encoder would split is quoted with the escapes it reads."""
import io
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve.engine.vision import Vision, _enc_path


class EncPath(unittest.TestCase):
    def test_a_simple_path_is_unchanged(self):
        self.assertEqual(_enc_path(r"C:\temp\img.png"), r"C:\temp\img.png")

    def test_a_path_with_a_space_is_quoted_and_escaped(self):
        self.assertEqual(_enc_path(r"C:\tmp space\img.png"), r'"C:\\tmp space\\img.png"')
        self.assertEqual(_enc_path(r'C:\tmp "x"\img.png'), r'"C:\\tmp \"x\"\\img.png"')

    def test_a_line_break_or_nul_is_refused(self):
        for bad in ("a\nb", "a\rb", "a\0b"):
            with self.assertRaises(ValueError):
                _enc_path(bad)

    def test_enc_writes_the_quoted_fields(self):
        v = Vision.__new__(Vision)
        v.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("OK 7 2 2 5\n"), poll=lambda: None)
        v.stopped = False
        line = v._enc(Path(r"C:\tmp space\img.png"), Path(r"C:\tmp space\out.sve"))
        self.assertEqual(line, "OK 7 2 2 5")
        self.assertEqual(v.proc.stdin.getvalue(),
                         'ENC "C:\\\\tmp space\\\\img.png" "C:\\\\tmp space\\\\out.sve"\n')


if __name__ == "__main__":
    unittest.main()
