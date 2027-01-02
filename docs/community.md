# Community runs

[basaltllm.com/community](https://basaltllm.com/community/) lists benchmark runs submitted by users, all taken with the same preset so the rows compare. Each run is one file, `docs/community/runs/<model>/<id>.json`, and the preset all of them share is `docs/community/preset.json`. When a run lands on `main`, an action copies the files into the table the page reads, so a merged run shows up within minutes.

## Add your run

1. Stop any running Basalt server to free the GPUs, then run `basalt-bench --community --model PACK --submitter NAME`. On an [integrated GPU](arm64.md), add `--power-label W` with the system power limit in watts. Omit it for discrete cards.

   The bench starts the engine once per measurement, shows load progress on stderr, writes its row under `docs/community/runs/` and prints it. GPU 0 runs alone by default. For more cards, list the main card first and give a mode, for example `--gpu 0,1 --gpu-mode peer` or `--gpu 0,1 --gpu-mode split --gpu-share 3,1`. The row records power and sampled clocks for each card the engine identifies, including peers. See [GPUs](configuration/gpus.md) for the modes and shares each model supports.
2. `--submitter NAME` is required: the name you want shown (one name with no spaces, up to 40 characters; it is not verified). `--notes TEXT` (up to 200 characters, no links, `@` or markup) is optional; you can also add or edit `notes` in the JSON file by hand.
3. Review the new file under `docs/community/runs/`, commit it and open a pull request. The file name is the run's id (see below): if you already have a run of the same setup, the bench overwrites that file. It keeps the existing `notes` unless you provide new ones with `--notes`. `--community-dir DIR` writes under another community folder (the one holding `runs/`). If the bench could not write the file, it prints the row and says where to save it.

### From a release archive

Release archives omit `docs/community/` and `tools/check_benchmarks.py`. Clone the repository at your release tag and pass `--community-dir CLONE/docs/community` to `basalt-bench --community`. Run the checker and commit the row from that clone, then open a pull request from your fork. The archive alone cannot submit a run.

The row records the executable version (`engine_version`) and build revision (`commit`), the registered model name
(`model`), the weight format (`quant`) and the KV cache format (`kv`). UD packs that mix expert
block types use the UD tag in their name, for example `IQ2_XS`. A pack whose expert types were chosen by
layer names them all, for example `Q6_K-Q5_K`. Compare rows for the same model.

The build revision identifies the code that ran the benchmark, not the commit that submitted the result. In [the runs data](https://basaltllm.com/api/runs), `submission_commit` is the last commit that changed the run file (`run_path`). Its filename without `.json` is the setup's `run_id`, which stays the same when the result is updated or the list is reordered.

The preset selects INT8 KV when the model supports it and does not mark it experimental. Otherwise it
uses the model's registered community format: FP8 for DeepSeek and ERNIE-5.5-Flash, experimental
INT8 for [Hy4.1-flash](models/hy41-flash.md). A model without one, such as Hy4-flash, runs its default.

A run whose experts partly sit on the SSD prints a row, and the row marks its regime: `ssd_experts` (how many routed experts are held only on the file) and `ssd_experts_gib` (their size in GiB). The 27B has no experts: the bench instead refuses a row if any of its weights sit in host RAM; its token embedding, which the engine keeps in page-locked RAM by design, and the `--vision dynamic` encoder, which waits in RAM and loads per request, do not count.

Optional fields, recorded by `--community` before the engine starts (`basalt-bench --hardware` prints them alone):

- `cpu`: the processor and its physical core count, e.g. "AMD Ryzen 9 9950X, 16 cores".
- `ram_gbps`: host RAM read speed in GB/s, one thread per physical core streaming a 2 GiB buffer, best of several passes.
- per GPU, `pcie`: the link as the driver reports it, e.g. "5.0 x16": the maximum generation (the current one drops at idle) and the current width (the maximum width is the card's, not the slot's, so a slot shared between two cards reads x8).
- per GPU, `h2d_gbps`: pinned host-to-device copy speed in GB/s, best of several 256 MiB copies.

After each measured benchmark request, `--community` samples the SM and memory clocks of the engine's GPUs. The row's optional per-GPU `sm_mhz` and `mem_mhz` report the highest positive reading of each clock (MHz); a field is omitted when it was never observed.

Optional fields, recorded by `--community` from the same three decode requests (older rows lack them; `decode_tps` keeps its meaning, so old and new rows compare):

- `decode_conv_tps`, `decode_struct_tps`, `decode_prose_tps`: that fixture's generated tokens over its decode time. `decode_tps` stays the sum of the three fixtures' tokens over the sum of their decode times (token-weighted, not the mean of these three).
- `accept_conv_pct`, `accept_struct_pct`, `accept_prose_pct`: draft tokens the model accepted over draft tokens it offered, in percent, and `draft_len_conv`, `draft_len_struct`, `draft_len_prose`: the mean number of draft tokens offered per decode window. Both are left out for a fixture the model did not draft in.
- `ple_io`: for models with a PLE/Engram n-gram table, the active `--ple-io` mode reported by the engine (`direct` or `ram`). Omitted on models without a table and on older rows.
- `engine_args`: the arguments the preset passed the engine, without the model path (at most 300 characters).

The bench writes the file in the house format. After a hand edit, run `python3 tools/check_benchmarks.py --fix docs/community`; it rewrites the files in the house format and validates the folder. CI runs the same checker without `--fix` and fails on any other format. A benchmark-only pull request skips the full build.

## One file per setup

The checker compares the submitter (ASCII case-insensitive), model, quant, CPU, RAM size, system, every GPU in order (name, VRAM and power limit), and the GPU mode and share ratio in `engine_args`. A missing hardware field matches either value. An omitted mode or share matches only another omission. GPU ordinals, context length and KV format do not affect the id.

The same cards can have separate runs for different modes or proportions. The planner, bench and checker reduce `--gpu-share` to the smallest whole numbers in card order. For example, `3,1`, `6,2`, `0.75,0.25` and `+3e0,1e0` all use `3,1` for planning and in the id. Reversing the split to `1,3` gives a different file.

The folder is the model's name in ASCII lower case. The id is the first 12 hex digits of the SHA-256 of the compact JSON array `[submitter, model, quant, cpu, ram_gib, os, [[gpu name, vram_gib, power_w], ...]]`, with the submitter in ASCII lower case, whole numbers and `""` for a missing CPU. If either GPU flag is present, append two strings to the outer array in order, mode then shares, using `""` for an omitted flag. See `row_id` in `tools/check_benchmarks.py`.

Keep existing files at their original paths, including files whose id omits the GPU mode and shares. The bench updates a matching setup in place and keeps its notes unless you pass new ones with `--notes`. It records the latest arguments, except that a file named with unreduced weights keeps their original spelling in `--gpu-share` so its id still matches. A run with no recorded mode stays separate from a run with an explicit mode.

If several filenames match the same setup, the bench reports the conflicting paths and leaves the files untouched. Keep one file for that setup before rerunning the bench.
