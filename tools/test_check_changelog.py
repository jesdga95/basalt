"""Tests for check_changelog: the Summary line's place and length, the index row, the cutoff, the release body."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import check_changelog as cc  # noqa: E402

TEXT = "Model X runs, with images and `--kv int8`; [read more](../models/x.md) | piped."
OLD_ROW = "| [0.10.0](0.10.0.md) | 2026-12-19 | An old row, not the entry's summary. |"


def entry(version: str, summary: str | None = TEXT) -> str:
    head = f"# {version}\n\n" + (f"Summary: {summary}\n\n" if summary is not None else "")
    intro = "2026-12-20. Taken from `main`: [building](../building.md), [0.10.0](0.10.0.md#fixes)."
    return head + intro + "\n\n## Fixes\n\n- One.\n"


def row(version: str, summary: str = TEXT) -> str:
    cell = summary.replace("|", "\\|")
    return f"| [{version}]({version}.md) | 2026-12-20 | {cell} |"


class Checker(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.write("0.10.0.md", entry("0.10.0", None))

    def write(self, name: str, text: str):
        (self.dir / name).write_text(text, encoding="utf-8")

    def index(self, *rows: str):
        self.write("index.md", "# Changelog\n\n| Release | Date | Summary |\n| --- | --- | --- |\n"
                   + "\n".join(rows + (OLD_ROW,)) + "\n")

    def release(self, version: str = "0.10.1", text: str = None, summary: str | None = TEXT):
        self.write(f"{version}.md", text if text is not None else entry(version, summary))

    def test_an_entry_with_its_summary_and_row_passes(self):
        self.release()
        self.index(row("0.10.1"))
        self.assertEqual(cc.problems(self.dir), [])

    def test_entries_up_to_the_cutoff_are_exempt_and_later_ones_are_not(self):
        self.write("0.9.0.md", entry("0.9.0", None))
        for v in ("0.10.1", "0.11.0", "1.0.0"):
            self.release(v, summary=None)
        self.index(row("0.10.1"), row("0.11.0"), row("1.0.0"))
        self.assertEqual(sorted(p.split(":")[0] for p in cc.problems(self.dir)), ["0.10.1.md", "0.11.0.md", "1.0.0.md"])

    def test_a_missing_summary_fails(self):
        self.release(summary=None)
        self.index(row("0.10.1"))
        self.assertIn("line 3 must be `Summary: <text>`", cc.problems(self.dir)[0])

    def test_a_summary_not_right_after_the_title_fails(self):
        for text in ("# 0.10.1\nSummary: a.\n\nIntro.\n",                  # no blank line before it
                     "# 0.10.1\n\nIntro.\n\nSummary: a.\n",                # below the intro
                     "# 0.10.1\n\nSummary: a.\nIntro.\n",                  # runs into the intro
                     "# 0.10.1\n\nSummary: a.\nand a second line.\n\nIntro.\n",
                     "# 0.10.1\n\nsummary: a.\n\nIntro.\n"):
            with self.subTest(text=text):
                self.release(text=text)
                self.index(row("0.10.1", "a."))
                self.assertEqual(len(cc.problems(self.dir)), 1)

    def test_a_wrong_title_fails(self):
        self.release(text=entry("0.10.2"))
        self.index(row("0.10.1"))
        self.assertIn("line 1 must be the title `# 0.10.1`", cc.problems(self.dir)[0])

    def test_the_limit_counts_the_text_with_its_code_and_links(self):
        for n, ok in ((cc.SUMMARY_LIMIT, True), (cc.SUMMARY_LIMIT + 1, False)):
            with self.subTest(n=n):
                text = "`x` [y](z.md) " + "a" * (n - 14)
                self.release(summary=text)
                self.index(row("0.10.1", text))
                found = cc.problems(self.dir)
                self.assertEqual(found, [] if ok else [f"0.10.1.md: the summary has {n} characters (the limit is 280)"])

    def test_an_empty_or_padded_summary_fails(self):
        for text in ("", " a.", "a. "):
            with self.subTest(text=text):
                self.release(text=f"# 0.10.1\n\nSummary: {text}\n\nIntro.\n")
                self.index(row("0.10.1", "a."))
                self.assertEqual(len(cc.problems(self.dir)), 1)

    def test_the_index_row_must_carry_the_same_text(self):
        self.release()
        self.index(row("0.10.1", TEXT + " More."))
        self.assertEqual(cc.problems(self.dir), ["index.md: the Summary cell of 0.10.1 is not the entry's summary"])
        self.index()
        self.assertEqual(cc.problems(self.dir), ["index.md: no row for 0.10.1"])

    def test_an_entry_not_named_as_a_version_fails(self):
        self.write("notes.md", "x")
        self.index()
        self.assertEqual(cc.problems(self.dir), ["notes.md: an entry is named X.Y.Z.md"])

    def test_summary_reads_a_release_tag(self):
        self.release()
        self.index(row("0.10.1"))
        self.assertEqual(cc.summary(self.dir, "v0.10.1"), TEXT)
        for tag, why in (("v0.10.0", "have no summary"), ("0.10.1", "not a release tag"), ("v0.10.2", "no such entry")):
            with self.subTest(tag=tag):
                with self.assertRaisesRegex(cc.ChangelogError, why):
                    cc.summary(self.dir, tag)

    def test_the_body_opens_with_the_summary_and_links_point_at_the_tag(self):
        self.release()
        self.index(row("0.10.1"))
        base = "https://github.com/o/n/blob/v0.10.1/docs/"
        self.assertEqual(cc.body(self.dir, "v0.10.1", "o/n"),
                         TEXT.replace("../models/x.md", base + "models/x.md") + "\n\n"
                         f"2026-12-20. Taken from `main`: [building]({base}building.md), "
                         f"[0.10.0]({base}changelog/0.10.0.md#fixes).\n\n## Fixes\n\n- One.\n")


class Command(unittest.TestCase):
    def run_tool(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(TOOLS / "check_changelog.py"), *args],
                              capture_output=True, text=True)

    def test_the_repository_changelog_passes(self):
        r = self.run_tool()
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_release_skips_test_builds_and_exempt_releases(self):
        for tag in ("v0.10.0-issue12", "v0.10.0"):
            with self.subTest(tag=tag):
                r = self.run_tool("--release", tag)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_summary_of_an_exempt_release_fails(self):
        r = self.run_tool("--summary", "v0.10.0", "--repo", "o/n")
        self.assertEqual(r.returncode, 1)
        self.assertIn("have no summary", r.stderr)


if __name__ == "__main__":
    unittest.main()
