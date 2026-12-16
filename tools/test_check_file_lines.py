"""Tests for check_file_lines: what counts as source, the limit, the vendored exemption and its ties to the tree."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import check_file_lines as cfl  # noqa: E402

LICENSES = " ".join(cfl.VENDORED)        # a licence file that names every vendored path
PRESENT = [v + "x.h" if v.endswith("/") else v for v in cfl.VENDORED] + sorted(cfl.OWN)   # so no entry is stale


class Limit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, path: str, lines: int, end: str = "\n") -> str:
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x\n" * (lines - 1) + "x" + end, encoding="utf-8")
        return path

    def found(self, *files: str, licenses: str = LICENSES) -> list[str]:
        return cfl.problems(self.root, list(files) + PRESENT, licenses)

    def test_a_source_file_at_the_limit_passes_and_one_line_more_fails(self):
        ok = self.write("src/a.cpp", cfl.LIMIT)
        long = self.write("src/b.cpp", cfl.LIMIT + 1)
        self.assertEqual(self.found(ok, long), [f"src/b.cpp: {cfl.LIMIT + 1} lines (the limit is {cfl.LIMIT})"])

    def test_lines_are_counted_as_wc_does(self):
        # no newline after the last line: wc -l says LIMIT, so it passes
        self.assertEqual(self.found(self.write("a.py", cfl.LIMIT + 1, end="")), [])

    def test_tests_and_build_files_are_source(self):
        files = [self.write(p, cfl.LIMIT + 1) for p in ("tests/t_test.cpp", "serve/tests/test_x.py", "CMakeLists.txt",
                                                        "cmake/models.cmake", "serve/web/app.js", "k/a.cu", "k/a.inc",
                                                        ".github/workflows/ci.yml")]
        self.assertEqual(len(self.found(*files)), len(files))

    def test_data_documents_and_binary_files_have_no_limit(self):
        files = [self.write(p, cfl.LIMIT * 5) for p in ("fixtures/golden.json", "docs/a.md", "data/vocab.txt",
                                                        "docs/img/a.gif", "web/fonts/a.woff2", "policies/p/weights.rmodel",
                                                        "THIRD_PARTY_LICENSES")]
        self.assertEqual(self.found(*files), [])

    def test_the_longest_file_comes_first(self):
        a, b = self.write("a.py", cfl.LIMIT + 5), self.write("b.py", cfl.LIMIT + 50)
        self.assertEqual([line.split(":")[0] for line in self.found(a, b)], ["b.py", "a.py"])

    def test_an_unknown_file_type_fails_until_it_is_classified(self):
        found = self.found(self.write("src/a.zig", 3))
        self.assertEqual(len(found), 1)
        self.assertIn("src/a.zig: unclassified", found[0])

    def test_vendored_code_is_exempt(self):
        files = [self.write(p, cfl.LIMIT * 3) for p in ("src/prefill/mmq/mmq.cuh", "src/vision/stb_image.h",
                                                        "tools/ggufq.py", "include/basalt/ggml/deep/er.h")]
        self.assertEqual(cfl.problems(self.root, files + PRESENT, LICENSES), [])

    def test_a_vendored_file_name_is_exempt_only_at_its_path(self):
        found = self.found(self.write("src/other/stb_image.h", cfl.LIMIT + 1), self.write("xtools/ggufq.py", cfl.LIMIT + 1))
        self.assertEqual(len(found), 2)

    def test_basalt_files_in_a_vendored_directory_keep_the_limit(self):
        own = sorted(cfl.OWN)[0]
        self.write(own, cfl.LIMIT + 1)
        self.assertEqual(self.found(), [f"{own}: {cfl.LIMIT + 1} lines (the limit is {cfl.LIMIT})"])

    def test_a_vendored_path_the_licence_file_does_not_name_fails(self):
        gone = cfl.VENDORED[0]
        found = self.found(licenses=LICENSES.replace(gone, ""))
        self.assertEqual(found, [f"{gone}: listed as vendored but THIRD_PARTY_LICENSES does not name it"])

    def test_a_vendored_path_with_no_file_fails(self):
        gone = cfl.VENDORED[-1]
        found = cfl.problems(self.root, [f for f in PRESENT if not cfl.under(f, gone)], LICENSES)
        self.assertEqual(found, [f"{gone}: listed as vendored but no tracked file is there"])


class Tree(unittest.TestCase):
    """The lists against this checkout; the line counts themselves are the CI step's job."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.files = cfl.tracked(ROOT)
        except (OSError, subprocess.CalledProcessError):
            raise unittest.SkipTest("not a git checkout")

    def test_every_tracked_file_is_classified(self):
        self.assertEqual([f for f in self.files if cfl.kind(f) is None], [])

    def test_every_vendored_path_is_named_in_the_licence_file_and_exists(self):
        licenses = (ROOT / "THIRD_PARTY_LICENSES").read_text(encoding="utf-8")
        for v in cfl.VENDORED:
            self.assertIn(v, licenses)
            self.assertTrue(any(cfl.under(f, v) for f in self.files), v)

    def test_own_files_are_tracked_inside_a_vendored_directory(self):
        for own in cfl.OWN:
            self.assertIn(own, self.files)
            self.assertTrue(any(v.endswith("/") and own.startswith(v) for v in cfl.VENDORED), own)

    def test_no_list_names_an_extension_twice(self):
        self.assertEqual(cfl.SOURCE & cfl.DATA, frozenset())
        self.assertEqual(cfl.SOURCE_NAMES & cfl.DATA_NAMES, frozenset())


if __name__ == "__main__":
    unittest.main()
