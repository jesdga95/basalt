# Expert-cache capture and recurrent residual training

These tools collect and replay routing traces for the opt-in policy described in [expert policy packages](../../docs/architecture/expert-policy-packages.md). They support the retained DeepSeek context-residual experiment; they do not establish a universal cache predictor or support another LLM without its own capture and validation.

## Inputs and causality

A corpus directory has `manifest.json` with `status: complete`, the model and engine identities, and `tasks`. Each successful task records its source, whole-task split (`train`, `validation`, or `test`), user turns, prompt files, output, log, profile, expert trace, and placement. A task has `users`, a list of user turns, and `session_tasks`, matching provenance for those turns. Whole tasks never cross splits.

Diverse chat, coding, reasoning, tool-use, multilingual, and long-context sources are useful. Split before inspecting policy results. A small or self-authored corpus is a development set, not universal training data. Do not use another model's token ids or assume that an activation-quantization calibration set is representative of expert-cache behavior.

Traces use explicit diagnostic flags. Capture disables conversation-disk caching; its only writes are the requested traces, logs, prompts, outputs, and manifest. The manifest retains exact commands, engine and profile hashes, RAM/VRAM placement, timing, read counts, and process memory where available. Process swap is a performance and SSD-wear concern, not a token-identity invalidation condition.

## Sequential capture

`capture_sessions.py` interleaves independent user tasks on one persistent engine without concurrent requests. The source corpus must have enough tasks for four-turn training sessions and five-turn evaluation sessions. Use `--train-sessions 1 --eval-sessions 0` for a single-session smoke only, not a generalization claim.

```sh
PYTHONPATH=tools/expert_cache python3 tools/expert_cache/capture_sessions.py \
  --corpus SOURCE_CORPUS --model MODEL.basalt --engine BIN/basalt \
  --profile MODEL.prof --out SESSION_CORPUS --session session-train-00 \
  --train-sessions 1 --eval-sessions 0 --max-new 128 \
  --resident-budget-gib 96 --ram-reserve-mib 16384 --expert-cache 600 \
  --vram-reserve-mib 1024 --max-context 8192 --main-homes 0 \
  --trace-events 204800 --router-scores --router-trace-limit 65536
```

For a package arm add `--policy package --policy-model PACKAGE_DIR`; omit both for LRU. Keep the engine, placement, session, and generation limits fixed when comparing them. `--force` recaptures an explicit selected task; otherwise exact commands resume. Do not silently move tasks between splits after looking at results.

`capture.py` captures a JSONL task plan. `--multi-turn` keeps one engine conversation, while the session helper uses independent turns. A continuation must have the exact previous prompt plus generated token ids; a mismatch is rejected, never repaired into a different prompt. `--router-context 16` or `32` records a bounded current router-input projection. The package supplies its own required projection during runtime even when raw router tracing is off.

`sequence_data.py` decodes tier traces and future reuse distances. `router_scores.py` validates that raw scores reproduce the selected top-k, allowing only bitwise ties at the cutoff. `context_features.py` joins the projection with full-current-prompt, current-user, current-token, turn-index, and end/special-token features. The first generated input is the last prompt token; later inputs are already emitted tokens. Request resets reset semantic recurrence but do not reset physical cache residency.

## Training and evaluation

Use [the package training driver](../expert_policy/train.py) rather than an architecture-specific engine flag. `recurrent.py` provides the context stage's GRU and reuse heads. `gradient_replay.py` supplies bounded RMSProp dark experience replay for the residual: raw features, delayed hard labels, and soft logits share a fixed reservoir. Labels arrive only after their horizons and never cross an unresolved request boundary.

`recurrent_replay.py` evaluates LRU, the frozen context model, and a candidate residual against recorded placements and read timings. Disk estimates and assumed inference overhead are not end-to-end speed. Select a frozen checkpoint on whole-request validation reads and measured cost before inspecting test tasks. Preserve per-source and per-task results, not only an aggregate average.

`recurrent_parity.py` exports a real fixture for `expert_policy_parity_test PACKAGE_DIR PARITY.bin`. Its residual parity format includes the expert profile and initial VRAM placement. C++ score parity must stay within `1e-5`; token identity and raw-router equality are separate exact checks.

`live_eval.py --model MODEL.basalt --prompt PROMPT.ids --engine BIN/basalt --package PACKAGE_DIR --profile MODEL.prof --out ABBA --guard` runs the same fixed-placement cold-process A1/B1/B2/A2 comparison. It records the engine and complete package hashes, exact token/placement identity, timed policy work, per-process swap, and raw commands. Existing arms must match those hashes and commands to resume.

Before enabling a new package on real workloads, compare cold processes in A1/B1/B2/A2 order at a stated GPU power limit. Report tokens/s, decode-window timing, reads, model and projection overhead, run spread, process swap, and fixed RAM/VRAM placement. Keep the package opt-in until independent multi-turn and workload-switching tests support a stronger claim. Runtime prefetch and online weight updates are not part of this pipeline.
