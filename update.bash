#!/usr/bin/env bash
# Update to upstream main keeping the local patch commits on top: the commits
# this checkout adds to upstream are replayed (rebase) after every pull.
# On a conflict: resolve the files git names, `git rebase --continue`, or
# `git rebase --abort` to back out.
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted tracked changes: commit or stash them first" >&2
    exit 1
fi

git fetch origin
git branch --show-current
git ls-remote --heads origin

if ! git pull --rebase origin main; then
    echo "conflict replaying the local commits: resolve, then 'git rebase --continue' (or --abort)" >&2
    exit 1
fi

echo "local commits on top of $(git rev-parse --short origin/main):"
git log --oneline origin/main..HEAD
