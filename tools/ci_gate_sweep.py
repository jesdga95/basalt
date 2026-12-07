"""One sweep of the CI gate: unstick fork runs, report failures, and check the evidence a PR claims.

The scheduled ci-gate workflow runs this once per tick with the workflow's token (pull-requests: write,
actions: write). Every action is idempotent and marker-edited like the community gate's comment: one comment
per kind per PR, edited in place, deleted when the condition clears. Nothing here merges or blocks.

    python3 tools/ci_gate_sweep.py --repo owner/name [--dry-run] [--only-approvals|--only-evidence|--only-failures]

Modes of the comment markers:
  <!-- ci-gate-approval -->   a fork run was waiting: the sweep approved it (or says a maintainer must)
  <!-- ci-gate-failure -->    the head commit's ci run failed: which job, link, artifact
  <!-- ci-gate-evidence -->   a performance or quality claim lacks part of its CONTRIBUTING evidence

Auto-approval of a fork run happens only for an author with at least one merged pull request in the
repository (--approve-veterans, the default in the workflow); first-time authors only get the comment.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_pr_evidence as ev  # noqa: E402

MARKERS = {
    "approval": "<!-- ci-gate-approval -->",
    "failure": "<!-- ci-gate-failure -->",
    "evidence": "<!-- ci-gate-evidence -->",
}


def gh(*args, **kw):
    """Run gh, return parsed JSON or stdout text; raises on failure unless ok=False."""
    ok = kw.pop("ok", True)
    p = subprocess.run(["gh", *args], capture_output=True, text=True)
    if p.returncode != 0:
        if ok:
            raise RuntimeError(f"gh {' '.join(args)}: {p.stderr.strip()}")
        return None
    return p.stdout


def gh_json(*args, **kw):
    """gh api with query arguments, one call. `gh api --paginate` prints one JSON array per page: collected."""
    paginate = kw.pop("paginate", False)
    sub = (["api", "--paginate"] if paginate else ["api"]) + list(args)
    out = gh(*sub)
    if not paginate:
        if out is None or not out.strip():
            return None
        try:
            return json.loads(out)
        except ValueError:
            return None
    items, dec, pos = [], json.JSONDecoder(), 0
    text = out or ""
    while pos < len(text):
        try:
            value, end = dec.raw_decode(text, pos)
        except ValueError:
            break
        if isinstance(value, list):
            items.extend(value)
        else:
            items.append(value)
        pos = end
        while pos < len(text) and text[pos] in " \n\r\t":
            pos += 1
    return items


def gh_list(*args):
    """One gh api call whose result is a JSON object holding an array (e.g. workflow_runs)."""
    out = gh_json(*args)
    if isinstance(out, dict):
        for v in out.values():
            if isinstance(v, list):
                return v
        return []
    return out or []


def api_list(*args):
    """gh api --paginate on a path whose query goes in the path (`gh api` has no separate query flag)."""
    path, *qs = args
    if qs:
        path += "?" + "&".join(qs)
    return gh_json(path, paginate=True) or []


# ---------------------------------------------------------------- comments

def existing_comment(repo, pr, marker):
    """The id of the PR's comment carrying this marker, if any."""
    for c in api_list(f"repos/{repo}/issues/{pr}/comments"):
        if marker in (c.get("body") or ""):
            return c["id"]
    return None


def post_comment(repo, pr, body, dry):
    if dry:
        print(f"[dry] would comment on #{pr}:\n{body}\n")
        return
    p = subprocess.run(["gh", "api", "-X", "POST", f"repos/{repo}/issues/{pr}/comments",
                        "-F", f"body={body}"], capture_output=True, text=True)
    if p.returncode != 0:
        print(f"comment on #{pr} failed: {p.stderr.strip()}", file=sys.stderr)


def edit_or_post(repo, pr, marker, body, dry):
    """Post the body, or edit the marker's comment in place, or delete it when the body is empty."""
    old = existing_comment(repo, pr, marker)
    if not body.strip():
        if old:
            if not dry:
                gh("api", "-X", "DELETE", f"repos/{repo}/issues/comments/{old}", ok=False)
            print(f"[{marker}] removed stale comment on #{pr}")
        return
    full = f"{marker}\n{body}"
    if old:
        if not dry:
            p = subprocess.run(["gh", "api", "-X", "PATCH", f"repos/{repo}/issues/comments/{old}",
                                "-F", f"body={full}"], capture_output=True, text=True)
            if p.returncode != 0:
                post_comment(repo, pr, full, dry)
        print(f"[{marker}] updated comment on #{pr}")
    else:
        post_comment(repo, pr, full, dry)
        print(f"[{marker}] posted comment on #{pr}")


# ---------------------------------------------------------------- approvals

def approved_authors(repo):
    """Logins with at least one merged PR: veterans whose fork runs the sweep approves itself."""
    prs = api_list(f"repos/{repo}/pulls", "state=closed")
    return {p["user"]["login"] for p in prs if p.get("merged_at")}


def sweep_approvals(repo, dry, veterans):
    runs = gh_list(f"repos/{repo}/actions/runs?status=action_required&per_page=100")
    for r in runs:
        prs = r.get("pull_requests") or []
        pr = prs[0]["number"] if prs else None
        head = r.get("head_branch") or "?"
        if not pr:
            print(f"run {r['id']} waits but has no PR; left alone")
            continue
        set_label(repo, pr, "ci-waiting-approval", True, dry)
        # The author: from the PR, not the run (a fork branch name means nothing).
        info = gh_json(f"repos/{repo}/pulls/{pr}") or {}
        author = (info.get("user") or {}).get("login", "")
        if author in veterans:
            if not dry:
                ok = gh("api", "-X", "POST", f"repos/{repo}/actions/runs/{r['id']}/approve", ok=False)
                if ok is None:
                    print(f"approve of run {r['id']} (PR #{pr}) failed; left for a maintainer")
                    continue
            edit_or_post(repo, pr, MARKERS["approval"],
                         f"Approved the waiting CI run for this pull request (author has merged work here).\n\n"
                         f"_Posted by the ci-gate sweep; it approves runs from contributors with a merged PR._", dry)
            print(f"approved run {r['id']} (PR #{pr}, author {author})")
        else:
            edit_or_post(repo, pr, MARKERS["approval"],
                         f"The CI run for this pull request is waiting for a maintainer's approval "
                         f"(first pull request from {author} here, so the sweep will not approve it). "
                         f"A maintainer can approve it from the Actions tab, or a `/review` comment approves "
                         f"every waiting run of this pull request.", dry)
            print(f"commented on first-timer PR #{pr} (author {author})")


# ---------------------------------------------------------------- labels

STATE_LABELS = {
    "needs-evidence": "A performance or quality claim in the description lacks part of its evidence",
    "ci-waiting-approval": "The pull request's CI run waits for a maintainer's approval",
    "stale-pr": "Open and untouched for a long time: a human should triage it",
}


def ensure_label(repo, name, dry):
    if not dry:
        gh("label", "create", name, "--repo", repo, "--color", "F9D0C4",
           "--description", STATE_LABELS[name], "--force", ok=False)


def set_label(repo, pr, name, on, dry):
    """Add or remove one state label, logging what happened."""
    if dry:
        print(f"[dry] {'+' if on else '-'}{name} on #{pr}")
        return
    ensure_label(repo, name, dry)
    path = f"repos/{repo}/issues/{pr}/labels/{name}"
    ok = gh("api", "--silent", "-X", ("POST" if on else "DELETE"),
            f"repos/{repo}/issues/{pr}/labels" if on else path,
            "-f", f"labels[]={name}" if on else "", ok=False)
    print(f"{'+' if on else '-'}{name} on #{pr}" + ("" if ok is not None else " (failed)"))


# ---------------------------------------------------------------- failures

def clear_waiting_labels(repo, dry):
    """A PR whose run no longer waits loses the label: the sweep only sets it while a run waits."""
    prs = api_list(f"repos/{repo}/pulls", "state=open&per_page=100")
    waiting = set()
    for r in gh_list(f"repos/{repo}/actions/runs?status=action_required&per_page=100"):
        for p in (r.get("pull_requests") or []):
            if isinstance(p, dict):
                waiting.add(p["number"])
    for p in prs:
        if p["number"] not in waiting:
            labels = {l["name"] for l in (p.get("labels") or [])}
            if "ci-waiting-approval" in labels:
                set_label(repo, p["number"], "ci-waiting-approval", False, dry)


def sweep_stale(repo, dry, days=14):
    """`stale-pr` on open pull requests untouched for `days`: a human-triage list, never an auto-close."""
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc)
    for p in api_list(f"repos/{repo}/pulls", "state=open&per_page=100"):
        labels = {l["name"] for l in (p.get("labels") or [])}
        try:
            when = datetime.datetime.fromisoformat((p.get("updated_at") or "").replace("Z", "+00:00"))
        except ValueError:
            continue
        stale = (now - when).days >= days
        if stale and "stale-pr" not in labels:
            set_label(repo, p["number"], "stale-pr", True, dry)
        elif not stale and "stale-pr" in labels:
            set_label(repo, p["number"], "stale-pr", False, dry)


def sweep_failures(repo, dry):
    prs = api_list(f"repos/{repo}/pulls", "state=open&per_page=100")
    for p in prs:
        pr, sha = p["number"], p["head"]["sha"]
        runs = gh_json(f"repos/{repo}/actions/runs?head_sha={sha}&per_page=30") or {}
        ci = [r for r in (runs.get("workflow_runs") or []) if r.get("name") == "ci"
              and r.get("event") == "pull_request"]
        ci.sort(key=lambda r: r["created_at"], reverse=True)
        body = ""
        if ci and ci[0]["conclusion"] == "failure":
            run = ci[0]
            jobs = gh_json(f"repos/{repo}/actions/runs/{run['id']}/jobs") or {}
            failed = [j["name"] for j in (jobs.get("jobs") or []) if j.get("conclusion") == "failure"]
            body = (f"The `ci` run for this pull request's latest commit failed"
                    f"{' (' + ', '.join(failed[:4]) + ')' if failed else ' (no job reported a failure; see the run)'}.\n\n"
                    f"Run: {run['html_url']}\n\n"
                    f"Test logs, when the failure is a test, are in the run's `test-logs-*` artifacts. "
                    f"A new push re-runs the checks.")
        edit_or_post(repo, pr, MARKERS["failure"], body, dry)


# ---------------------------------------------------------------- evidence

def sweep_evidence(repo, dry):
    prs = api_list(f"repos/{repo}/pulls", "state=open&per_page=100")
    for p in prs:
        pr = p["number"]
        body_text = p.get("body") or ""
        r = ev.check(body_text)
        if not r["missing"]:
            edit_or_post(repo, pr, MARKERS["evidence"], "", dry)   # clears a stale comment
            set_label(repo, pr, "needs-evidence", False, dry)
            continue
        lines = ["The description makes a claim whose evidence [CONTRIBUTING.md](../blob/main/CONTRIBUTING.md) "
                 "asks a reviewer to be able to check. Missing:"]
        lines += [f"- {m}" for m in r["missing"]]
        lines += ["", "If the numbers came from a run, add the revisions, the power limit and the raw output "
                  "or a link; if nothing measurable moved, say so the way other PRs do "
                  "(`no kernel and no numeric path moved`). A maintainer may also waive this.",
                  "", "_Posted by the ci-gate sweep; it checks the description's text and can be wrong._"]
        edit_or_post(repo, pr, MARKERS["evidence"], "\n".join(lines), dry)
        set_label(repo, pr, "needs-evidence", True, dry)
        print(f"[evidence] #{pr}: {len(r['missing'])} missing")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dry-run", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--only-approvals", action="store_true")
    mode.add_argument("--only-failures", action="store_true")
    mode.add_argument("--only-evidence", action="store_true")
    mode.add_argument("--only-stale", action="store_true")
    ap.add_argument("--no-approve-veterans", action="store_true",
                    help="comment on every waiting fork run instead of approving veterans'")
    args = ap.parse_args(argv)

    everything = not (args.only_approvals or args.only_failures or args.only_evidence or args.only_stale)
    if args.only_approvals or everything:
        sweep_approvals(args.repo, args.dry_run,
                        veterans=set() if args.no_approve_veterans else approved_authors(args.repo))
    if args.only_failures or everything:
        sweep_failures(args.repo, args.dry_run)
    if everything or args.only_approvals:
        clear_waiting_labels(args.repo, args.dry_run)
    if everything or args.only_stale:
        sweep_stale(args.repo, args.dry_run)
    if args.only_evidence or everything:
        sweep_evidence(args.repo, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))