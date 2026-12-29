"""Tests for check_changelog: the Summary line's place and length, the required sections, the index row, the cutoff,
the release body, and the history checks (Contributors against pull request authors, Upgrading against removed
flags)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import check_changelog as cc  # noqa: E402

TEXT = "Model X runs, with images and `--kv int8`; [read more](../models/x.md) | piped."
OLD_ROW = "| [0.10.0](0.10.0.md) | 2026-12-19 | An old row, not the entry's summary. |"


INTRO = "2026-12-20. Taken from `main`: [building](../building.md), [0.10.0](0.10.0.md#fixes).\n"
HIGHLIGHTS = "## Highlights\n\n- One.\n- Two.\n- Three.\n"
TAIL = "## Fixes\n\n- A fix.\n\n## Upgrading\n\nNothing to change.\n\n## Contributors\n\n@alice, @Bob-2 and Carol.\n"


def entry(version: str, summary: str | None = TEXT, rest: str = INTRO + "\n" + HIGHLIGHTS + "\n" + TAIL) -> str:
    head = f"# {version}\n\n" + (f"Summary: {summary}\n\n" if summary is not None else "")
    return head + rest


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

    def test_release_body_keeps_links_inside_examples_literal(self):
        example = "~~~markdown\n[building](../building.md)\n~~~"
        self.release(text=entry("0.10.1", rest=INTRO + "\n" + HIGHLIGHTS + "\n" + example + "\n\n" + TAIL))
        self.index(row("0.10.1"))
        body = cc.body(self.dir, "v0.10.1", "o/n")
        self.assertIn(example, body)
        self.assertIn("[building](https://github.com/o/n/blob/v0.10.1/docs/building.md)", body)

    def test_the_body_opens_with_the_summary_and_links_point_at_the_tag(self):
        self.release()
        self.index(row("0.10.1"))
        base = "https://github.com/o/n/blob/v0.10.1/docs/"
        self.assertEqual(cc.body(self.dir, "v0.10.1", "o/n"),
                         TEXT.replace("../models/x.md", base + "models/x.md") + "\n\n"
                         f"2026-12-20. Taken from `main`: [building]({base}building.md), "
                         f"[0.10.0]({base}changelog/0.10.0.md#fixes).\n\n" + HIGHLIGHTS + "\n" + TAIL)


class Structure(unittest.TestCase):
    def found(self, rest: str) -> list[str]:
        return cc.structure_problems("0.10.1", entry("0.10.1", rest=rest))

    def test_the_skeleton_passes_with_any_sections_between_highlights_and_upgrading(self):
        self.assertEqual(self.found(INTRO + "\n" + HIGHLIGHTS + "\n## Server\n\n### Fixes\n\n- x\n\n" + TAIL), [])
        self.assertEqual(self.found(INTRO + "\n" + HIGHLIGHTS + "\n" + TAIL[TAIL.index("## Upgrading"):]), [])

    def test_no_intro_fails(self):
        self.assertEqual(self.found("\n" + HIGHLIGHTS + "\n" + TAIL),
                         ["0.10.1.md: no intro paragraph between the Summary line and the first section"])

    def test_a_missing_or_doubled_required_section_fails(self):
        for name in cc.REQUIRED:
            with self.subTest(name=name):
                rest = (INTRO + "\n" + HIGHLIGHTS + "\n" + TAIL).replace(f"## {name}\n", "## Other\n")
                self.assertEqual(self.found(rest), [f"0.10.1.md: needs exactly one `## {name}` section (found 0)"])
        twice = INTRO + "\n" + HIGHLIGHTS + "\n" + HIGHLIGHTS + "\n" + TAIL
        self.assertEqual(self.found(twice), ["0.10.1.md: needs exactly one `## Highlights` section (found 2)"])

    def test_the_order_is_highlights_first_upgrading_and_contributors_last(self):
        self.assertEqual(self.found(INTRO + "\n## Models\n\n- x\n\n" + HIGHLIGHTS + "\n" + TAIL),
                         ["0.10.1.md: `## Highlights` must be the first section"])
        swapped = TAIL.replace("## Upgrading\n\nNothing to change.\n\n", "") + "\n## Upgrading\n\nNothing.\n"
        self.assertEqual(self.found(INTRO + "\n" + HIGHLIGHTS + "\n" + swapped),
                         ["0.10.1.md: `## Upgrading` and then `## Contributors` must be the last two sections"])

    def test_highlights_take_three_to_six_bullets(self):
        for n, ok in ((2, False), (3, True), (6, True), (7, False)):
            with self.subTest(n=n):
                hl = "## Highlights\n\nA line of prose.\n\n" + "".join(f"- {i}.\n  more of {i}.\n" for i in range(n))
                self.assertEqual(self.found(INTRO + "\n" + hl + "\n" + TAIL), [] if ok else
                                 [f"0.10.1.md: `## Highlights` has {n} bullets (it takes 3 to 6)"])

    def test_empty_upgrading_or_contributors_fails(self):
        for name in ("Upgrading", "Contributors"):
            with self.subTest(name=name):
                rest = INTRO + "\n" + HIGHLIGHTS + "\n## Upgrading\n\n" + (
                    "\n" if name == "Upgrading" else "Nothing to change.\n\n") + "## Contributors\n" + (
                    "\n@a\n" if name == "Upgrading" else "\n")
                self.assertEqual(self.found(rest), [f"0.10.1.md: `## {name}` is empty"])

    def test_example_list_items_do_not_count_as_highlights(self):
        highlights = "## Highlights\n\n- One.\n- Two.\n\n```yaml\n- example\n```\n"
        self.assertEqual(self.found(INTRO + "\n" + highlights + "\n" + TAIL),
                         ["0.10.1.md: `## Highlights` has 2 bullets (it takes 3 to 6)"])

    def test_a_heading_inside_a_code_block_is_not_a_section(self):
        rest = INTRO + "\n" + HIGHLIGHTS + "\n```\n## Upgrading\n```\n\n" + TAIL
        self.assertEqual(self.found(rest), [])

    def test_example_fences_do_not_expose_headings_or_hide_the_real_sections(self):
        for block in (
            "````markdown\n```\n## Upgrading\n```\n````",
            "  ~~~md\n```\n## Contributors\n   ~~~~  ",
            "```markdown\n```text\n## Highlights\n```",
        ):
            with self.subTest(block=block):
                self.assertEqual(self.found(INTRO + "\n" + HIGHLIGHTS + "\n" + block + "\n\n" + TAIL), [])


OLD_FLAGS = """
[engine]
model.flag = {value = "FILE", type = "string"}
kv-pool.flag = {value = "N", type = "string"}
threads.flag = {value = "N", type = "int", short = "-t"}
moved.flag = {type = "string"}
[server]
pool-affinity.flag = {value = "P", type = "string"}
pool-affinity.help = "x"
"""
NEW_FLAGS = """
[engine]
model.flag = {value = "FILE", type = "string"}
threads.flag = {value = "N", type = "int"}
[server]
moved.flag = {type = "string"}
"""


class History(unittest.TestCase):
    def test_the_previous_tag_is_the_highest_release_below(self):
        tags = ["v0.9.0", "v0.10.0", "v0.10.1", "v0.11.0", "v0.10.1-issue3", "v0.1.40.1", "v0.2.0"]
        self.assertEqual(cc.previous_tag(tags, "v0.10.1"), "v0.10.0")
        self.assertEqual(cc.previous_tag(tags, "v0.11.0"), "v0.10.1")
        with self.assertRaisesRegex(cc.ChangelogError, "no earlier release tag"):
            cc.previous_tag(["v0.11.0"], "v0.11.0")

    def test_pull_requests_are_the_subjects_ending_in_a_number(self):
        subjects = ["serve: x (#3707)", "kernels: y", "web: z (#12) ", "test: fixes #9 later", "a (#3707)"]
        self.assertEqual(cc.pr_numbers(subjects), [12, 3707])

    def test_history_counts_rebased_prs_and_keeps_explicit_credits(self):
        # Two rebased commits, a squash, an adaptation credited by number, and an issue reference.
        a, b, c, d, e = (ch * 40 for ch in "abcde")
        log = f"{a} first\n{b} second\n{c} squash (#3)\n{d} port (#4)\n{e} fix (#5)\n"
        rebased = dict(number=2, merged=True, mergeCommit=dict(oid=b), author=dict(login="dave", __typename="User"))
        squash = dict(number=3, merged=True, mergeCommit=dict(oid=c), author=dict(login="alice", __typename="User"))
        rows = [[rebased], [rebased], [squash], [], []]
        repo = {f"c{i}": dict(associatedPullRequests=dict(nodes=row, pageInfo=dict(hasNextPage=False)))
                for i, row in enumerate(rows)}
        reply = subprocess.CompletedProcess([], 0, json.dumps(dict(data=dict(repository=repo))))
        by_number = {3: ("alice", "User"), 4: ("erin", "User"), 5: None}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(cc, "run", side_effect=["v0.10.0", log, NEW_FLAGS, NEW_FLAGS]), \
                patch.object(cc, "pr_author", side_effect=lambda _, n: by_number[n]) as lookup, \
                patch.object(subprocess, "run", return_value=reply) as api:
            (Path(tmp) / "0.10.1.md").write_text(entry("0.10.1"), encoding="utf-8")
            self.assertEqual(cc.release_history_problems(Path(tmp), "v0.10.1", "owner/repo"), [
                "0.10.1.md: `## Contributors` does not name these authors of pull requests merged since v0.10.0: @dave, @erin",
            ])
            self.assertEqual([call.args[1] for call in lookup.call_args_list], [4, 5])
            api.assert_called_once()
            for oid in (a, b, c, d, e):
                self.assertIn(oid, " ".join(api.call_args.args[0]))

    def test_merged_authors_batches_and_uses_only_a_merged_tip(self):
        ids = [f"{i:040x}" for i in range(36)]
        author = dict(login="dave", __typename="User")
        other = dict(number=6, merged=True, mergeCommit=dict(oid="f" * 40), author=author)
        pending = dict(number=7, merged=False, mergeCommit=dict(oid=ids[0]), author=author)
        landed = dict(number=8, merged=True, mergeCommit=dict(oid=ids[-1]), author=author)

        def reply(rows):
            repo = {f"c{i}": dict(associatedPullRequests=dict(nodes=row, pageInfo=dict(hasNextPage=False)))
                    for i, row in enumerate(rows)}
            return subprocess.CompletedProcess([], 0, json.dumps(dict(data=dict(repository=repo))))

        with patch.object(subprocess, "run", side_effect=[reply([[other, pending]] + [[]] * 34), reply([[landed]])]) as api:
            self.assertEqual(cc.merged_authors("owner/repo", ids), {8: ("dave", "User")})
            self.assertEqual(api.call_count, 2)
            self.assertIn(ids[-1], " ".join(api.call_args.args[0]))

    def test_incomplete_commit_results_cannot_pass_the_history_check(self):
        more = dict(associatedPullRequests=dict(nodes=[], pageInfo=dict(hasNextPage=True)))
        for rc, text in [(1, ""), (0, "invalid"), (0, '{"errors":[{}],"data":{"repository":null}}'),
                         (0, '{"data":{"repository":null}}'), (0, '{"data":{"repository":{"c0":null}}}'),
                         (0, json.dumps(dict(data=dict(repository=dict(c0=more)))))]:
            with self.subTest(text=text), patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], rc, text, "lookup failed")), self.assertRaisesRegex(cc.ChangelogError, "owner/repo"):
                cc.merged_authors("owner/repo", ["a" * 40])

    def test_every_author_but_bots_is_named(self):
        authors = [("alice", "User"), ("bob-2", "User"), ("dave", "User"), ("dependabot[bot]", "Bot"),
                   ("helper", "Bot"), ("Owner", "User"), ("al", "User")]
        self.assertEqual(cc.missing_contributors("@alice, @Bob-2 and Carol.", authors), ["al", "dave", "Owner"])

    def test_removed_flags_must_be_named_in_upgrading(self):
        self.assertEqual(cc.unnamed_removed_flags("", OLD_FLAGS, NEW_FLAGS), ["--kv-pool", "--pool-affinity", "-t"])
        named = "`--kv-pool` is gone; the key `pool-affinity` is gone; `-t` is now `--threads`."
        self.assertEqual(cc.unnamed_removed_flags(named, OLD_FLAGS, NEW_FLAGS), [])
        self.assertEqual(cc.unnamed_removed_flags("--kv-pool-size; pool-affinity; -tx", OLD_FLAGS, NEW_FLAGS),
                         ["--kv-pool", "--pool-affinity", "-t"])

    def test_history_problems_name_what_is_missing(self):
        text = entry("0.10.1")
        authors = [("alice", "User"), ("dave", "User")]
        self.assertEqual(cc.history_problems("0.10.1", text, OLD_FLAGS, NEW_FLAGS, authors, "v0.10.0"), [
            "0.10.1.md: `## Contributors` does not name these authors of pull requests merged since v0.10.0: @dave",
            "0.10.1.md: `## Upgrading` does not name these flags removed since v0.10.0: --kv-pool, --pool-affinity, -t",
        ])
        self.assertEqual(cc.history_problems("0.10.1", text, NEW_FLAGS, NEW_FLAGS, authors[:1], "v0.10.0"), [])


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
