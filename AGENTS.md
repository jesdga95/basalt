# AGENTS.md

Basalt-Ada runs local inference on NVIDIA Ada Lovelace (`sm_89`) GPUs on Linux and Windows x64.
Build and test with `-DCMAKE_CUDA_ARCHITECTURES=89`. The main GPU must be Ada. Mixture-of-experts models
can also use system RAM and peer GPUs. The optional `-DPEER_AMPERE=ON` enables Ampere peer expert tiers only.

The C++/CUDA engine is in `src/` and `include/`, with each model under `src/models/<model>`.
The Python server in `serve/` provides OpenAI- and Anthropic-compatible APIs.

## Rules

Follow [CONTRIBUTING.md](CONTRIBUTING.md) in full, along with these agent-specific rules.

- **Preserve the fork's target.** Keep Ada as the main GPU target when integrating upstream work. Leave existing upstream architecture paths intact and verify that new kernels and their callers work on `sm_89`.
- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Don’t claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits).
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**
