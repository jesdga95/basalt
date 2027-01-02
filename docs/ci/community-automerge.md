# Community benchmark auto-merge and /review

Two workflows (community auto-merge and the `/review` comment) call OpenAI-compatible models through `tools/llm_review.py` (urllib, no dependencies).

## Community auto-merge

`community.yml` (on `pull_request`, no secrets) keeps validating the table. `community-review.yml` (on `pull_request_target`) decides what happens to a pull request that touches `docs/community/`. It checks out only the base commit and reads the pull request's run files through the API as data; nothing from the head is run.

Order, enforced by the workflow and by `llm_review.decide`:

1. **Gate** (`tools/community_gate.py`, no secrets). Any failure stops here: no model call, label `community-needs-changes` and a comment with the reasons.
   - only files under `docs/community/runs/` changed (`MODEL/ID.json`, one row each), and each was added, modified or deleted. Anything else is a failure with its reason, including `preset.json` and `docs/community/benchmarks.json`. A modified or added file must be valid for `check_benchmarks.py`: the house format byte for byte, the folder of the model's slug and the id of its setup as its name, and no other file with the same setup (submitter, model, quant, hardware, GPU mode and shares). At most 12 files are added or modified. The base is the commit the branch started from (the merge base), read from that commit's `docs/community/runs/`. What each change does:
     - an added file uses the [id of its setup](../community.md#one-file-per-setup) with shares reduced to whole numbers. An existing file can keep an id that omits the GPU layout or uses the original share weights only when its mode and share ratio stay the same.
     - a modified file is an updated row, checked like a new one; it can merge automatically only when the pull request author's login is the `submitter` of the row both before and after (case-insensitive), otherwise it goes to a person (`community-needs-review`);
     - a deleted file always goes to a person;
   - `preset` is `community-1` (the `submitter` is a display name and may differ from the PR author; the model review rejects an abusive one);
   - free text (submitter, notes, cpu, quant, GPU names, engine_args) has no link, domain, `@`, markup characters or invisible/direction characters, stays within its length cap, and never says LOSSY;
   - `engine_args` holds only `--gpu`, `--gpu-mode`, `--gpu-share`, `--max-context` and `--kv` with valid values (the preset's own arguments; `basalt-bench --community` refuses any other flag);
     - GPU flags may appear once each. The card numbers must be distinct and match the count in `gpus`. A mode or shares need at least two cards, with one weight per card when shares are given.
   - `commit` is an ancestor of `origin/main`, so it is a build of this repository;
   - numbers, for each added or modified file: compare with earlier rows of the same model with the same GPU names in the same order. Check that `decode_tps` and `prefill_16k_tps` fall between the earlier minimum divided by 2.5 and the earlier maximum multiplied by 2.5. If a multi-GPU rate is outside that band and only one earlier value exists for that metric, a person reviews it instead of rejecting it on that comparison alone. The ceilings are 2000 tok/s for decode and 40000 tok/s for prefill. The ratio `prefill_64k_tps / prefill_16k_tps` must be between 0.3 and 6. If there is no comparable row, a person reviews the submission without a model call.
2. **Model review** (only after a pass, `tools/llm_review.py`). It sees the added and modified rows and the check results, reasoning effort `none`, temperature 0, with the rows declared untrusted data. It answers `{"verdict": "auto_merge" | "needs_human" | "reject", "reason": "..."}`; anything else, a timeout, an API error or a missing key is `needs_human`. It can only downgrade: the one merge needs a passing gate and `auto_merge`.
3. **Act** (`community_apply.py`, job `act`).
   - `auto_merge`: squash-merge, pinned to the reviewed head commit (`--match-head-commit`), with the App token.
   - `needs_human`: label `community-needs-review` and a review request to jesdga95.
   - `reject`: label `community-rejected` and one neutral comment. The pull request is never closed.

`COMMUNITY_AUTOMERGE`: only the exact value `live` merges. Unset, `shadow`, `test` or a typo is shadow: labels, review requests and comments only (a row that would merge gets `community-auto-merge` and a comment; in live it gets the same label and is merged). A shadow comment ends with the mode and why nothing merged; a live comment has no mode note.

Security model: the review runs from base code with secrets only in the one model step; a fork pull request cannot change what runs. Jobs have minimal `permissions` (the deciding job is read-only; the acting job has no `contents: write`); the merge token is a GitHub App token minted only in a merge run; the comments use a second App token scoped to pull requests only. Model output only selects a label. Reasons shown in comments are stripped of links, mentions and markup. Actions are pinned by SHA.

### Setup (once, on GitHub)

1. Secret `LLM_API_KEY` (repository secrets). Variables `LLM_BASE_URL` (the API root, such as `https://api.openai.com/v1`), `CODE_REVIEW_MODEL` (the community review, `/review` and `/ask`) and `CODE_REVIEW_DEEP_MODEL` (`/review deep`).
2. Variable `COMMUNITY_AUTOMERGE` = `test` (shadow). The workflow creates the labels itself.
3. GitHub App (`basalt-code-review-bot`), which merges and also posts the community and `/review` comments (they fall back to `github-actions` while it is not configured): Settings, Developer settings, GitHub Apps, New. Name it such as `basalt-code-review-bot`, no webhook, repository permissions Contents: read and write, Pull requests: read and write, installable on this account only. Generate a private key. Install it on `jesdga95/basalt` only.
4. Repository variable `BASALT_REVIEW_APP_CLIENT_ID` (the App's client ID) and secret `BASALT_REVIEW_APP_PRIVATE_KEY` (the whole `.pem`).
5. Ruleset `main` (Settings, Rules, Rulesets): Bypass list, Add bypass, choose the App, mode "Always". The ruleset requires a pull request, which the merge API call would otherwise fail; the bypass lets the App's squash merge through while everyone else still needs a pull request. No status checks are required.
6. Run `python3 tools/community_calibrate.py --review` with `LLM_API_KEY`, `LLM_BASE_URL` and `CODE_REVIEW_MODEL` in the environment and look at the table.
7. After shadow runs on real pull requests look right, set `COMMUNITY_AUTOMERGE` to `live`. Setting anything else turns merging off again.

## /review

A comment on a pull request that starts with `/review` and is written by `jesdga95` with author association OWNER runs `review.yml`. The command takes an optional mode before the focus text:

```
/review                                         the model in CODE_REVIEW_MODEL
/review check the locking in cpu_experts.cpp
/review deep                                    the smarter model in CODE_REVIEW_DEEP_MODEL
/review deep check the locking in cpu_experts.cpp
```

`deep` counts only as the first word. The rest of the comment, newlines kept, is the focus. The footer names the model. `/review`, `/review deep` and `/ask` run at `medium` reasoning effort. It also approves the pull request's CI runs that wait for a maintainer (a fork's first runs, `action_required` on its head commit), so `/review` is the "Approve and run workflows" click too. The workflow reacts with 👀 while it runs, reads the diff with `gh pr diff` (data; no checkout of the pull request), and posts one comment.

`tools/code_review.py` splits the diff per file, skips generated, data and binary files (`data/`, `*.ids`, lock files, images, the community table), numbers the new-file lines, cuts a file past about 6k tokens at a hunk, sends chunks of about 7k tokens within a 40k token budget, and tells the model the rules of `AGENTS.md` and `CONTRIBUTING.md`. Replies must match the review schema (a two-to-three sentence plain summary, a verdict and the findings); the comment opens with the verdict in bold (**Merge**, **Merge with changes**, **Product decision** or **Needs additional review**; with several parts the worst one, and a part that failed makes it Needs additional review), then the summary, a **Product decision:** line naming any changed default, user-visible behavior, removed option or new dependency (flagged even when the code is right), then the validated findings ranked high to low with `file:line`, or `No findings.` Parts that failed or were skipped are named.

## /ask

A comment that starts with `/ask`, from the same author as `/review`, runs the same `review.yml` with a question instead of a review. It uses the model in `CODE_REVIEW_MODEL` and has no modes: everything after `/ask` is the question (up to 1,500 characters):

```
/ask what does the /v1/models row look like for a dense model?
/ask how does modelfile.py decide the quantization?
```

`tools/code_review.py --ask` makes one request: the question, the pull request's title and description, the diff (the files the question names by path or file name come first, then the rest in order) and the changed files whole, within the size of one review request. The model answers in plain markdown, cites `file:line`, says what is missing when the material does not answer, and has no verdict and no findings. It runs nothing, so an example output (a payload, a log line) is built from the code and tests and labeled as constructed. Files that did not fit are named under the answer. The answer is posted as text with links, images, HTML and `@` mentions neutralized, cut at 8,000 characters, under the marker `<!-- basalt-code-ask -->` and a footer naming the model. Unlike `/review`, `/ask` does not approve the pull request's waiting CI runs. Each `/ask` stands alone: earlier comments are not given to the model.

## Community snapshot sync

`community-sync.yml` runs on every push to `main` that touches `docs/community/runs/**`, `docs/community/preset.json` or `tools/community_sync.py`, and by hand (`workflow_dispatch`). The sync validates the run files, adds [each file's id, path and submission commit](../community.md) and writes the whole list, `{"preset", "runs"}` ordered by date and then id, to the R2 object `basalt-community/runs.json`. The landing page's Worker serves that object as `/api/runs`. The checkout needs full Git history and clean run files so the links identify the revisions being published.

- Setup (once): secrets `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`, the S3 credentials of an R2 token with Object Read & Write on the `basalt-community` bucket only (a bucket-scoped token is refused by Cloudflare's REST API, so the script writes through R2's S3 API and signs the request itself), variable `CLOUDFLARE_ACCOUNT_ID`. A missing value fails the run by name; there is no fallback.
- No half-written list: an object put replaces the old object whole, so a reader gets the old list or the new one. Invalid run files stop the run before anything is written.
- The runs used to be mirrored into a D1 table that the Worker queried on every page view. D1 bills every row a query reads, and the list is all of them, so that was replaced by the single object.
## Tests

`tools/test_community_gate.py` (gate with fixture files, the mode rule, workflow structure), `tools/test_community_sync.py` (the snapshot sync) and `tools/test_llm_review.py` (client against a local HTTP server, verdict parsing, review chunking) run in the CI lint job.
