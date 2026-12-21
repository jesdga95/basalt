#!/usr/bin/env python3
"""Every release entry in docs/changelog opens with a one-line summary, and the index row carries the same text.

    python3 tools/check_changelog.py                                        # every entry in scope, and its index row
    python3 tools/check_changelog.py --release TAG [--dir D]                # one release's entry and row (release.yml)
    python3 tools/check_changelog.py --summary vX.Y.Z --repo O/N [--dir D]  # its summary (release-discord.yml)
    python3 tools/check_changelog.py --body vX.Y.Z --repo O/N [--dir D]     # its GitHub Release body

An entry docs/changelog/X.Y.Z.md starts with the title `# X.Y.Z`, a blank line, then `Summary: <text>` on one line,
then a blank line. The text is plain sentences (inline code and links count toward the limit) of at most
SUMMARY_LIMIT characters, and the index row's Summary cell is the same text (a `|` written `\\|` there). The summary
is what the Discord announcement posts, and the opening line of the GitHub Release body.

--summary and --body point relative links at the files at the tag on GitHub. --dir reads the changelog from another
folder, such as one taken from the release's tag.
"""
import argparse
import pathlib
import posixpath
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "docs" / "changelog"
SUMMARY_LIMIT = 280
# Entries up to this version were written before the Summary line existed; they are not checked.
CUTOFF = (0, 10, 0)

VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")
TAG = re.compile(r"v(\d+\.\d+\.\d+)")
PREFIX = "Summary: "


class ChangelogError(Exception):
    pass


def version_of(text: str) -> tuple[int, int, int]:
    m = VERSION.fullmatch(text)
    if not m:
        raise ChangelogError(f"{text}: not a version X.Y.Z")
    return tuple(int(g) for g in m.groups())


def in_scope(version: str) -> bool:
    return version_of(version) > CUTOFF


def summary_of(version: str, entry: str) -> str:
    """The entry's summary text; ChangelogError names what is wrong."""
    lines = entry.split("\n")
    where = f"{version}.md"
    if not lines or lines[0] != f"# {version}":
        raise ChangelogError(f"{where}: line 1 must be the title `# {version}`")
    if len(lines) < 4 or lines[1] != "" or not lines[2].startswith(PREFIX) or lines[3] != "":
        raise ChangelogError(f"{where}: line 3 must be `{PREFIX}<text>`, with a blank line before and after it")
    text = lines[2][len(PREFIX):]
    if not text or text != text.strip():
        raise ChangelogError(f"{where}: the summary is empty or has spaces around it")
    if len(text) > SUMMARY_LIMIT:
        raise ChangelogError(f"{where}: the summary has {len(text)} characters (the limit is {SUMMARY_LIMIT})")
    return text


def index_rows(index: str) -> dict[str, str]:
    """Version -> Summary cell (with `\\|` read as `|`) of every release row in the index."""
    rows = {}
    for line in index.split("\n"):
        m = re.fullmatch(r"\| \[(\d+\.\d+\.\d+)\]\(\1\.md\) \| [^|]* \| (.*) \|", line)
        if m:
            rows[m.group(1)] = m.group(2).replace("\\|", "|")
    return rows


def release_problems(folder: pathlib.Path, version: str) -> list[str]:
    """What fails the check for one entry in scope and its index row."""
    path = folder / f"{version}.md"
    if not path.is_file():
        return [f"{version}.md: no such entry in {folder}"]
    try:
        text = summary_of(version, path.read_text(encoding="utf-8"))
    except ChangelogError as e:
        return [str(e)]
    row = index_rows((folder / "index.md").read_text(encoding="utf-8")).get(version)
    if row is None:
        return [f"index.md: no row for {version}"]
    if row != text:
        return [f"index.md: the Summary cell of {version} is not the entry's summary"]
    return []


def problems(folder: pathlib.Path) -> list[str]:
    """What fails the check for every entry in `folder`, one line each."""
    out = []
    for path in sorted(folder.glob("*.md")):
        if path.name == "index.md":
            continue
        try:
            scope = in_scope(path.stem)
        except ChangelogError:
            out.append(f"{path.name}: an entry is named X.Y.Z.md")
            continue
        if scope:
            out += release_problems(folder, path.stem)
    return out


def release_version(tag: str) -> str:
    m = TAG.fullmatch(tag)
    if not m:
        raise ChangelogError(f"{tag}: not a release tag vX.Y.Z")
    return m.group(1)


def summary(folder: pathlib.Path, tag: str) -> str:
    version = release_version(tag)
    if not in_scope(version):
        raise ChangelogError(f"{tag}: entries up to {'.'.join(map(str, CUTOFF))} have no summary")
    found = release_problems(folder, version)
    if found:
        raise ChangelogError("; ".join(found))
    return summary_of(version, (folder / f"{version}.md").read_text(encoding="utf-8"))


def absolute_links(line: str, tag: str, repo: str) -> str:
    """`line` with its relative links pointing at the files at the tag on GitHub."""
    base = f"https://github.com/{repo}/blob/{tag}/"

    def link(m: re.Match) -> str:
        target = m.group(1)
        if re.match(r"[a-z]+:|#", target):
            return m.group(0)
        path, _, anchor = target.partition("#")
        url = base + posixpath.normpath(posixpath.join("docs/changelog", path))
        return f"]({url}{'#' + anchor if anchor else ''})"

    return re.sub(r"\]\(([^)\s]+)\)", link, line)


def body(folder: pathlib.Path, tag: str, repo: str) -> str:
    """The GitHub Release body: the entry without its title, the summary as the opening line without its label,
    and relative links pointing at the files at the tag."""
    lines = [summary(folder, tag)] + (folder / f"{release_version(tag)}.md").read_text(encoding="utf-8").split("\n")[3:]
    return "\n".join(absolute_links(line, tag, repo) for line in lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=pathlib.Path, default=CHANGELOG, help="the changelog folder (docs/changelog)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--release", metavar="TAG", help="check one release's entry and index row")
    mode.add_argument("--summary", metavar="TAG", help="print one release's summary")
    mode.add_argument("--body", metavar="TAG", help="print one release's GitHub Release body")
    ap.add_argument("--repo", help="OWNER/NAME, for the links of --summary and --body")
    args = ap.parse_args()
    try:
        if (args.summary or args.body) and not args.repo:
            ap.error("--summary and --body need --repo")
        if args.summary:
            print(absolute_links(summary(args.dir, args.summary), args.summary, args.repo))
            return 0
        if args.body:
            sys.stdout.write(body(args.dir, args.body, args.repo))
            return 0
        if args.release:
            if not TAG.fullmatch(args.release):
                print(f"{args.release}: not a release tag vX.Y.Z (a test build); no entry checked")
                return 0
            version = release_version(args.release)
            if not in_scope(version):
                print(f"{args.release}: written before the Summary line; not checked")
                return 0
            found = release_problems(args.dir, version)
        else:
            found = problems(args.dir)
    except ChangelogError as e:
        print(f"changelog: {e}", file=sys.stderr)
        return 1
    if found:
        print(f"changelog: {len(found)} problems:", file=sys.stderr)
        for line in found:
            print("  " + line, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
