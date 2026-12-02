#!/usr/bin/env bash
# Update to upstream main keeping the local patch commits on top: the commits
# this checkout adds to upstream are replayed (rebase) after every pull.
# A patch commit upstream has since implemented itself is dropped after the
# rebase, with a NOTICE naming it: the commit stays in the reflog, so an
# agent can still diff it against upstream before the patch is treated as
# properly merged. Only what upstream still lacks rides on along.
# quick-build.bash (a Release build for sm_120 of qwen4exp and deepseek41)
# rides along the same way: run it after an update.
# On a conflict: resolve the files git names, `git rebase --continue`, or
# `git rebase --abort` to back out.
# UPDATE_BASH_DROP_ONLY=1 skips fetch/pull and runs only the drop pass.
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${UPDATE_BASH_DROP_ONLY:-}" ]; then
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
fi

# One pair per local patch: the commit subject, and a check that upstream
# does the same. A moved or renamed file fails the check, keeping the commit:
# carrying one extra patch is better than dropping the wrong one.
PATCH_GREP='^serve: llama\.cpp timings on the Anthropic responses'
patch_check() { git show origin/main:serve/api/anthropic.py 2>/dev/null | grep -q '"timings"'; }

if patch_check; then
    dropped=$(git log --format='  %h %s' --grep="$PATCH_GREP" origin/main..HEAD)
    if [ -n "$dropped" ]; then
        # the kept commits before the reset: afterwards origin/main..HEAD is empty
        keep=$(git rev-list --reverse --invert-grep --grep="$PATCH_GREP" origin/main..HEAD)
        tip=$(git rev-parse HEAD)
        ok=1
        git reset --hard origin/main >/dev/null
        for c in $keep; do
            git cherry-pick "$c" >/dev/null 2>&1 || { ok=0; break; }
        done
        if [ "$ok" = 1 ]; then
            {
                echo "NOTICE: upstream basalt now ships Anthropic timings itself; dropped the redundant commit(s):"
                printf '%s\n' "$dropped"
                echo "NOTICE: still in the reflog — cherry-pick or diff one against upstream to confirm the"
                echo "NOTICE: upstream form covers this checkout before treating the patch as merged."
            } >&2
        else
            git cherry-pick --abort 2>/dev/null || true
            git reset --hard "$tip" >/dev/null
            echo "NOTICE: upstream now ships Anthropic timings, but the automatic drop conflicted;" >&2
            echo "NOTICE: the local commits were left untouched:" >&2
            printf '%s\n' "$dropped" >&2
        fi
    fi
fi

echo "local commits on top of $(git rev-parse --short origin/main):"
git log --oneline origin/main..HEAD
