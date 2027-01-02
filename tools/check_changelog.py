#!/usr/bin/env python3
"""Every release entry in docs/changelog has a one-line summary and the required sections, and its index row the
same summary.

    python3 tools/check_changelog.py                                        # every entry in scope, and its index row
    python3 tools/check_changelog.py --release TAG [--dir D]                # one release's entry and row
    python3 tools/check_changelog.py --release TAG --history --repo O/N [--dir D]  # and its history (release.yml)
    python3 tools/check_changelog.py --summary vX.Y.Z --repo O/N [--dir D]  # its summary (release-discord.yml)
    python3 tools/check_changelog.py --body vX.Y.Z --repo O/N [--dir D]     # its GitHub Release body

An entry docs/changelog/X.Y.Z.md has these parts, in this order:

    # X.Y.Z
    (blank)
    Summary: <text>
    (blank)
    an intro paragraph
    ## Highlights        3 to 6 bullets
    ## ...               any other sections, named and ordered freely
    ## Upgrading         not empty ("Nothing to change." when there is nothing)
    ## Contributors      the last section: @login for each pull request author since the previous release

The summary is plain sentences (inline code and links count toward the limit) of at most SUMMARY_LIMIT characters,
and the index row's Summary cell is the same text (a `|` written `\\|` there). The summary is what the Discord
announcement posts, and the opening line of the GitHub Release body.

--history (release.yml, with the repository's history and GitHub's API) also checks that `## Contributors` names as
`@login` every author of a pull request merged between the previous release tag and this one, the owner included and bots aside. This
includes rebased pull requests and ports credited with `(#N)`. `## Upgrading` names every flag of the previous
tag's data/flags.toml that no program has any more (as `--name`, `-x`, or the config key `name` in backticks).

--summary and --body point relative links at the files at the tag on GitHub. --dir reads the changelog from another
folder, such as one taken from the release's tag.
"""
import argparse
import json
import pathlib
import posixpath
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "docs" / "changelog"
SUMMARY_LIMIT = 280
# Entries up to this version were written before the Summary line existed; they are not checked.
CUTOFF = (0, 10, 0)

VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")
TAG = re.compile(r"v(\d+\.\d+\.\d+)")
PREFIX = "Summary: "
REQUIRED = ("Highlights", "Upgrading", "Contributors")
HIGHLIGHTS = (3, 6)   # bullets in `## Highlights`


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


def fenced_lines(lines: list[str]) -> Iterator[tuple[str, bool]]:
    """Yield each line and whether it belongs to a code block, including the fence lines."""
    fence = None
    for line in lines:
        in_code = fence is not None
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if marker:
            run, rest = marker.groups()
            if fence is None:
                if run[0] == "~" or "`" not in rest:
                    fence = run
            elif run.startswith(fence) and not rest.strip(" \t"):
                fence = None
        yield line, in_code or fence is not None


def sections(entry: str) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """The lines between the Summary line and the first `## ` heading, and each `## ` section as (name, lines).
    Lines inside a fenced code block are never headings."""
    intro, out = [], []
    for line, in_code in fenced_lines(entry.split("\n")[3:]):
        if not in_code and line.startswith("## "):
            out.append((line[3:].strip(), []))
        else:
            (out[-1][1] if out else intro).append(line)
    return intro, out


def structure_problems(version: str, entry: str) -> list[str]:
    """The required parts of an entry after its Summary line: an intro paragraph, `## Highlights` first with
    HIGHLIGHTS bullets, any other sections, then `## Upgrading` and `## Contributors` last, neither empty."""
    where = f"{version}.md"
    intro, found = sections(entry)
    names = [name for name, _ in found]
    out = []
    if not any(line.strip() for line in intro):
        out.append(f"{where}: no intro paragraph between the Summary line and the first section")
    for name in REQUIRED:
        if names.count(name) != 1:
            out.append(f"{where}: needs exactly one `## {name}` section (found {names.count(name)})")
    if out:
        return out
    if names[0] != "Highlights":
        out.append(f"{where}: `## Highlights` must be the first section")
    if names[-2:] != ["Upgrading", "Contributors"]:
        out.append(f"{where}: `## Upgrading` and then `## Contributors` must be the last two sections")
    body = dict(found)
    bullets = sum(1 for line, in_code in fenced_lines(body["Highlights"]) if not in_code and line.startswith("- "))
    if not HIGHLIGHTS[0] <= bullets <= HIGHLIGHTS[1]:
        out.append(f"{where}: `## Highlights` has {bullets} bullets (it takes {HIGHLIGHTS[0]} to {HIGHLIGHTS[1]})")
    for name in ("Upgrading", "Contributors"):
        if not any(line.strip() for line in body[name]):
            out.append(f"{where}: `## {name}` is empty")
    return out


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
    entry = path.read_text(encoding="utf-8")
    try:
        text = summary_of(version, entry)
    except ChangelogError as e:
        return [str(e)]
    out = structure_problems(version, entry)
    row = index_rows((folder / "index.md").read_text(encoding="utf-8")).get(version)
    if row is None:
        out.append(f"index.md: no row for {version}")
    elif row != text:
        out.append(f"index.md: the Summary cell of {version} is not the entry's summary")
    return out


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
    return "\n".join(line if in_code else absolute_links(line, tag, repo) for line, in_code in fenced_lines(lines))


# --- history checks (release.yml only: they need the tags, the commits between them and GitHub's pull requests) ---

def previous_tag(tags: list[str], tag: str) -> str:
    """The highest release tag vX.Y.Z below `tag`."""
    mine = version_of(release_version(tag))
    older = [t for t in tags if TAG.fullmatch(t) and version_of(t[1:]) < mine]
    if not older:
        raise ChangelogError(f"{tag}: no earlier release tag")
    return max(older, key=lambda t: version_of(t[1:]))


def pr_numbers(subjects: list[str]) -> list[int]:
    """Numbers credited in subjects ending in `(#N)`, including squashes and manually adapted changes."""
    return sorted({int(m.group(1)) for s in subjects if (m := re.search(r"\(#(\d+)\)$", s.strip()))})


def is_bot(login: str, kind: str) -> bool:
    return kind == "Bot" or login.endswith("[bot]")


def missing_contributors(section: str, authors: list[tuple[str, str]]) -> list[str]:
    """The pull request authors, as (login, account type), that `## Contributors` does not name as `@login`.
    Bots are not listed; the repository's owner is."""
    want = {login for login, kind in authors if not is_bot(login, kind)}
    return sorted((x for x in want if not re.search(rf"@{re.escape(x)}(?![\w-])", section, re.IGNORECASE)),
                  key=str.lower)


def flag_spellings(toml_text: str) -> set[str]:
    """Every flag of data/flags.toml, as it is typed (`--name`, or `-x` for a short option), over all programs."""
    out = set()
    for program in tomllib.loads(toml_text).values():
        for name, entry in program.items():
            if isinstance(entry, dict) and "flag" in entry:
                out.add(name if name.startswith("-") else "--" + name)
                if isinstance(entry["flag"], dict) and "short" in entry["flag"]:
                    out.add(entry["flag"]["short"])
    return out


def unnamed_removed_flags(section: str, old_toml: str, new_toml: str) -> list[str]:
    """Flags in the previous release's data/flags.toml and in no program of this one's that `## Upgrading` does not
    name (as `--name`, or as the config key `name` in backticks)."""
    gone = flag_spellings(old_toml) - flag_spellings(new_toml)
    return sorted(f for f in gone
                  if not re.search(rf"(?<![\w-])({re.escape(f)}|`{re.escape(f.lstrip('-'))}`)(?![\w-])", section))


def history_problems(version: str, entry: str, old_toml: str, new_toml: str, authors: list[tuple[str, str]],
                     previous: str) -> list[str]:
    body = dict(sections(entry)[1])
    out = []
    missing = missing_contributors("\n".join(body["Contributors"]), authors)
    if missing:
        out.append(f"{version}.md: `## Contributors` does not name these authors of pull requests merged since "
                   f"{previous}: " + ", ".join("@" + m for m in missing))
    gone = unnamed_removed_flags("\n".join(body["Upgrading"]), old_toml, new_toml)
    if gone:
        out.append(f"{version}.md: `## Upgrading` does not name these flags removed since {previous}: "
                   + ", ".join(gone))
    return out


def run(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout


def pr_author(repo: str, number: int) -> tuple[str, str] | None:
    """(login, account type) of pull request `number`, or None when the number is an issue."""
    r = subprocess.run(["gh", "api", f"repos/{repo}/pulls/{number}", "--jq", "[.user.login, .user.type] | @tsv"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        if "HTTP 404" in r.stderr:
            return None
        raise ChangelogError(f"gh api repos/{repo}/pulls/{number}: {r.stderr.strip()}")
    login, kind = r.stdout.strip().split("\t")
    return login, kind


def merged_authors(repo: str, commits: list[str]) -> dict[int, tuple[str, str]]:
    """A rebase keeps the author's subjects, with no PR number. Ask GitHub about the commits in the tag
    range in batches, counting a PR once, where its last commit landed."""
    owner, separator, name = repo.partition("/")
    if not owner or not separator or not name:
        raise ChangelogError("--repo must be OWNER/NAME")
    authors = {}
    batch_size = 35
    for start in range(0, len(commits), batch_size):
        batch = commits[start:start + batch_size]
        fields = "\n".join(f'c{i}: object(oid: "{oid}") {{ ...prs }}' for i, oid in enumerate(batch))
        query = """query($owner: String!, $name: String!) {
          repository(owner: $owner, name: $name) {
        """ + fields + """
          }
        }
        fragment prs on Commit {
          associatedPullRequests(first: 100) {
            pageInfo { hasNextPage }
            nodes { number merged mergeCommit { oid } author { login __typename } }
          }
        }"""
        r = subprocess.run(["gh", "api", "graphql", "-f", f"owner={owner}", "-f", f"name={name}", "-f", f"query={query}"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise ChangelogError(f"gh api graphql for {repo} at {batch[0]}: {r.stderr.strip()}")
        try:
            response = json.loads(r.stdout)
            if response.get("errors"):
                raise ChangelogError(f"{repo}: GitHub reported errors looking up commits from {batch[0]}")
            data = response["data"]["repository"]
            for i, oid in enumerate(batch):
                prs = data[f"c{i}"]["associatedPullRequests"]
                if prs["pageInfo"]["hasNextPage"]:
                    raise ChangelogError(f"{repo}: incomplete pull request list for {oid}")
                for pr in prs["nodes"]:
                    if not pr["merged"] or pr["mergeCommit"]["oid"] != oid:
                        continue
                    author = pr["author"]
                    if author:
                        authors[pr["number"]] = (author["login"], author["__typename"])
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
            raise ChangelogError(f"{repo}: incomplete GitHub response for commits from {batch[0]}") from e
    return authors


def release_history_problems(folder: pathlib.Path, tag: str, repo: str) -> list[str]:
    """history_problems for `tag`, from the git repository in the working directory and GitHub."""
    version = release_version(tag)
    previous = previous_tag(run("git", "tag", "--list", "v*").split(), tag)
    log = run("git", "log", "--format=%H %s", f"{previous}..{tag}")
    commits = {oid: subject for oid, _, subject in (line.partition(" ") for line in log.splitlines())}
    authors = merged_authors(repo, list(commits))
    # A manually adapted patch may credit a PR that GitHub never marked as merged.
    for n in pr_numbers(list(commits.values())):
        if n not in authors and (author := pr_author(repo, n)):
            authors[n] = author
    return history_problems(version, (folder / f"{version}.md").read_text(encoding="utf-8"),
                            run("git", "show", f"{previous}:data/flags.toml"),
                            run("git", "show", f"{tag}:data/flags.toml"),
                            list(authors.values()), previous)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=pathlib.Path, default=CHANGELOG, help="the changelog folder (docs/changelog)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--release", metavar="TAG", help="check one release's entry and index row")
    mode.add_argument("--summary", metavar="TAG", help="print one release's summary")
    mode.add_argument("--body", metavar="TAG", help="print one release's GitHub Release body")
    ap.add_argument("--history", action="store_true",
                    help="with --release: also check Contributors and Upgrading against git and GitHub")
    ap.add_argument("--repo", help="OWNER/NAME, for the links of --summary and --body and for --history")
    args = ap.parse_args()
    try:
        if (args.summary or args.body or args.history) and not args.repo:
            ap.error("--summary, --body and --history need --repo")
        if args.history and not args.release:
            ap.error("--history needs --release")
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
            if args.history and not found:
                found = release_history_problems(args.dir, args.release, args.repo)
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
