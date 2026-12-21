# The Manage page

Manage in the top bar opens the server's own model management: the packs the official repos offer, the models this
server runs, and the settings each one carries, edited in place and saved to the [config
file](configuration/index.md). The page needs the same API key the API takes when the server runs with one; without a
key it is open, like the rest of the console.

Downloads land in the models folder: `--models-dir DIR` names it, and the default is `models` beside the config file
(or beside the working directory when the server runs without a config). Parts of a multi-file pack download in part
order and land beside each other under part 1's name.

## Registered

The configured models, each with its state, its context and KV settings and its cards. Load, unload and sleep work as
in the [top bar's model menu](console.md#the-top-bar); a model whose start failed shows the engine's own reason on
its row. Unregister removes the model's entry from the config file and leaves the pack on disk; Delete removes the
entry and the pack's files, asked twice. A delete of a model that is loaded or parked is refused until it is
unloaded.

## Download

The packs the official repos publish, from the same repos the [model guides](models/index.md) link, with their size, their KV formats, the drafters the pack carries, the GPUs the
model runs on and whether the pack reads images. A row that is on disk shows that instead of a download button, and
a pack with no config entry offers Register: the entry is written to the config file, and the model appears after
the next start.

A download is resumable: the pack lands as a hidden part file beside its final name, the bytes continue from where
they stopped across restarts and cancels, and the file moves into place only when its SHA-256 matches what the repo
publishes. One pack downloads at a time; the downloading row shows its progress and a Cancel, and a download that a
restart cut in half picks up on its own on the next start.

## Settings

The config file's settings for the model the dropdown names, with the engine defaults and the server's own below.
What the engine would refuse is refused here with the engine's own line: a gpu-mode the model does not run, a KV
format it does not list, a vision setting on a pack with no tower. Every setting applies at the next start; the
banner at the bottom counts everything saved since the last one, and Restart now applies the whole set in one
restart.

An engine key that a model entry overrides says so under the row, naming the models that override it.

## The engine's word

The page does not guess a model's capabilities: the probes it shows reuse the same `--gpu-plan` answer a start runs.
What a pack supports, what it refuses and why, comes from the engine reading the pack.
