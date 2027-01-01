# Running the server

Settings: [configuration](configuration/index.md). Diagnostic flags: `bin/basalt --help`. The engine version and the commit it was built from: `bin/basalt --version`. Several models: [models and the router](configuration/models.md).

## Start-up

The page is up at once and the model loads behind it. The model has finished loading when its outline in the top bar turns green. The top bar reads the model name and its state in one line (`· Ready`, `· 42%` while it loads, `· Offline`); choosing a model in the picker loads it, and each model's row there has a power icon to load or unload it and a sleep icon to sleep or wake it; a refused load or unload shows its error in the bar. `/health` and `/metrics`
show the load: `load.percent` and `load.gib`, the GiB placed so far in one figure over every byte the model loads (a card, a second card, RAM, an n-gram table kept in RAM with `ple-io ram`). With [`--health-loading 503`](configuration/index.md), `/health` answers 503 with `progress`, `message` and `Retry-After` while a load runs, for a proxy in front that takes any 200 as ready. A failed start-up load ends the server. Requests wait during a load and get a 503 if it fails.

A start refused for its settings (a KV floor, the context or the slots do not fit) exits with code 78. The same applies
when a required Qwen4-exp native projection is incompatible with the pack's weight index. The server skips retries in
these cases. Any other failed start of a later load (a load from the picker, a swap, a
restart after the engine died) is retried after 15 s: once with several models configured, twice with one.

## External GPU ownership through unloading

On Windows or Linux send `POST /pause` with `{"unload":true}`. New inference and load requests receive 503.
Check `unload` even on HTTP 200. A `busy` value means previously admitted work may still use GPU resources.
Wait for outstanding requests to drain and retry until `unloaded` or `not loaded`. Remain paused throughout
external GPU use. Send `POST /wake` with `{}` to resume admission. Weights reload on demand.
Unloading discards live engine state.

## Concurrent requests

A model of several slots runs one request at a time unless `--max-running N` (config `"max-running"`) asks for more, up to its most
slots (64): vLLM's `max_num_seqs`. `--max-running 1` is the same as leaving it out. It makes the N slots from its KV pool while the pool still holds one conversation of the whole
`--max-context`, on one card or several alike, and admits a request when the pool backs its prompt; further requests wait in arrival
order. A start pays for the N it is given: the batch windows and the slots' shared buffers are sized for N slots' rows, so 8 slots
reserve less than 64 and one slot reserves least (the start log's expert cache or KV pool line is larger by what that leaves). One long agent session can hold most of the pool while short requests run beside it, and a
lone request reaches the whole context as a single slot does; the start log's `KV pool` line states the pool's size and the positions
it holds. When the pool runs short, idle conversations move to the conversation cache first (the longest idle first), then a new request
waits for a running one to end, and a running slot that cannot grow is preempted (its cells go to RAM and come back as they were).
`--kv-pool` (config `"kv-pool"`) sets how much of the pool is held from start. `on` (the default) grows and shrinks the pool with its
conversations. `--kv-pool N` (a count of tokens: `300000`, `300k` or `1M`; k is x1000, M is x1000000) allocates the KV of N tokens at start
and holds it until exit, a floor: above N the pool grows and shrinks as with `on`, never below N. `--kv-pool full` holds everything the
pool could need, `--max-running` x `--max-context`, all allocated at start and never trimmed: no slot waits for room or parks, at N times the
KV, and the process's VRAM stays flat. `--max-context` still caps every conversation, whatever N is. A start whose floor does not fit is
refused with the numbers and the largest N that does (with that N the start runs). A floor held from start is VRAM the expert tier does not get:
a small one fits the room the tier leaves for prompts and caches and changes nothing else, a larger one makes the tier smaller (the
start log says by how much). Qwen4 and Qwen3.8-Flash-Next hold the floor at the end of the start, once the expert cache is placed: a floor
that fits the VRAM left free beside the cache changes nothing else, a larger one takes the cache's last slots, as the conversations it
stands for would (the start log says how many), and one that does not fit is refused there.

A request's tokens are the same alone and batched (greedy) when every routed expert is computed on one side: all on the GPU
(Qwen4-35B-A3B resident) or all on the CPU. With experts split between VRAM and RAM (an expert cache, the CPU pool, the PCIe
share) a token's bits can depend on where its experts ran, which depends on the cache's history, so outputs can differ in the
last bits between runs and between alone and batched ([batching](architecture/batching.md#lossless-identity)).

GLM and ERNIE run one slot and take no slot flag. Every slot can reach the whole `--max-context`; a request longer than that is refused
with a 400 that names the length.

Each slot normally keeps up to three checkpoints (end of the system prompt, last two turns), so requests that share a long system prompt read it once,
and a turn that follows a client's side request in the same slot (a guess at the next message, sent with the chat so far) resumes
from the turn before it. The slots share a pool of page-locked RAM. One block is set aside for a save. If the remaining
blocks hold at most one checkpoint per slot, the server warns at startup. The pool normally evicts roots last.
If that would discard a turn as soon as it is saved, the pool drops the oldest lone root of an idle slot
instead, if one is available. Returning to that idle conversation may then require a longer read.
Use fewer slots, or raise `--checkpoint-pool-mib` if the pool limit is binding and host RAM permits.

On one card, `--prompt-cache-every N` (off by default) keeps up to four checkpoints inside a long message at multiples of N.
If a client shortens an earlier tool result or changes a question after a long document, the next read can resume at the last
checkpoint before the edit. These checkpoints use spare space in the pool, are evicted first and require `--prompt-cache` above zero.
Muse Glimmer accepts multiples of 2048, such as `--prompt-cache-every 4096`, so each checkpoint falls between prompt chunks.
Qwen4-exp packs (Flash-Next, Qwen4-35B-A3B) require an expert cache that holds every expert. Cutting a Qwen4-exp read into parts
can change rounding and the reply when two tokens are nearly tied.

With one slot and no conversation cache (`--conversation-cache-mib 0`, the default), a request on another prefix
moves the conversation it displaces to RAM, one at a time, if free RAM stays above the larger of `--conversation-cache-min-free-mib`
(default 2560) and `--ram-reserve-mib`. The conversation's
next turn resumes from it.

A park short of physical RAM first gives back the pages of the mapped experts view, which Windows does not count as free.
A park the RAM tier still has no room for sheds parked conversations, the ones the eviction policy picks, until its own physical-RAM
check passes; it is refused only when even an empty tier leaves too little free. The same shed serves an idle slot's conversation
leaving VRAM. A conversation written to the disk tier is preferred over shedding a park in RAM.

With neither conversation tier enabled, Qwen4 can feed full host K/V allocations from the old park into its replacement
and prepare missing allocations during decode or idle time. The spare storage is bounded by the live image's
need and the park's free-RAM floor. Idle without a live image drops the spare storage; the RAM guard can also
release it without losing a conversation. The engine signals the worker to stop before prompt reads and parks,
without waiting. Park admission accounts for the worker's in-flight segment.

With the RAM conversation cache enabled, continuing the latest turn does not
park the same conversation again. On displacement the RAM cache can reuse an image that covers the outgoing tokens,
images and checkpoints. It becomes the newest park; restoring it uses the older capture's running state, which need
not be bitwise identical to the outgoing state.

The engine tokenizes every prompt and matches it against what each slot holds, its checkpoints and the parked conversations. A reply
the client sends back unchanged continues them even when the model wrote it in other pieces than the tokenizer cuts.

### Session affinity

With several slots, a request that names its session goes to the slot that session's conversation sits in, so the next turn continues
the K/V already there. A text turn that omits the previous reply's thinking still prefers its session's slot when it
keeps the latest turn checkpoint. Sharing only the system prompt does not suffice.
The session is the first of these headers that is set, then the request body's `session_id`: `x-llm-flow-id`,
`x-claude-code-session-id`, `x-session-id`, `x-session-affinity`, `x-grok-conv-id`, `x-grok-session-id`. After those come the Codex
headers `thread-id`, then `session-id`. A request with none picks a
slot by the longest shared prefix, then the least recently used; a conversation more than twice as long as that prefix keeps its slot while another one the request may take, the session's own included, is empty, or holds next to nothing beyond the prefix and taking it costs far less. A session may hold several slots: a client may send one session id for a
session and its parallel subagents (Claude Code's `x-claude-code-session-id`, OpenCode's `X-Session-Id` and `x-session-affinity`, which
name the parent session), and each conversation keeps the slot its K/V is in. A request that continues none of the session's own slots
takes an unowned one first (but see the rule for a much longer conversation above), then an empty idle slot before displacing one of its own conversations.
A request without a session that takes an owned slot clears its previous session binding. Rather than replace a much longer unowned conversation, a sessionless request can reclaim a slot holding fewer than 1,024 tokens from an older session that is entirely idle.
If a parallel agent shares only a short prefix with a long conversation, it can take a shorter slot from an older session that is entirely idle and has another slot left.
When all slots are idle and owned, a new session may take an older session's slot if its shared start covers less than half of both its prompt and the matching conversation. The older slot may hold up to the length of the shared start more tokens than the matching conversation.
With `--max-running` above 1, agents cycling through more conversations than slots may have to read most of a displaced conversation again.
If RAM permits, give displaced conversations a [RAM budget](configuration/index.md#conversation-cache) with `--conversation-cache-mib` (default 0, off).
The server warns at startup when more than one conversation runs and the cache is off.

### Prompts beside decoding slots

A prompt of up to 16,384 tokens is read at once, and the slots wait a few seconds. A longer one is read beside them, on its own thread,
while the slots keep decoding. A short request that arrives meanwhile goes first at the end of the current chunk.
When the card has free memory for the read's buffers, the read keeps them outside the expert cache, which leaves the
decoding slots' experts where they are, so it does not change their replies. On a card without that room the read
borrows the cache's last slots, and a reply decoding beside it can then differ by near-ties.

## [The console log](running/console.md#the-console-log)

### [Request timing fields](running/console.md#request-timing-fields)

## [The stats page](running/console.md#the-stats-page)

## [The page on its own port: `--web-port`](running/console.md#the-page-on-its-own-port---web-port)

## [Parked conversations hold their RAM](running/memory.md#parked-conversations-hold-their-ram)

## [Conversations on disk: `--conversation-cache-disk-mib`](running/memory.md#conversations-on-disk---conversation-cache-disk-mib)

## [Sleep: `--idle-sleep`](running/memory.md#sleep---idle-sleep)

### [External GPU ownership: `POST /sleep` and `POST /wake`](running/memory.md#external-gpu-ownership-post-sleep-and-post-wake)

### [One model: `POST /sleep` and `POST /wake` with `{"model": NAME}`](running/memory.md#one-model-post-sleep-and-post-wake-with-model-name)

## [Lending VRAM: `POST /v1/vram`](running/memory.md#lending-vram-post-v1vram)

## [Flight recorder: `POST /v1/trace`](running/memory.md#flight-recorder-post-v1trace)

## [Emptying the conversation cache: `POST /v1/cache/clear`](running/memory.md#emptying-the-conversation-cache-post-v1cacheclear)

## [Memory floors](running/memory.md#memory-floors)

## Vision: `--vision`

`--vision off | dynamic | cpu | <GPU number>` (config: `"vision"` in a model entry or in the top-level `engine`; not in `server`). The encoder is Basalt's own, and all modes give bitwise
identical embeddings. All of them read the projector in place from the model file's `vision/mmproj` section. The text can still
differ between modes: the sidecar's VRAM cost shrinks the expert cache, and which experts run on the GPU or the CPU shifts the
last bits of the logits, so a greedy answer can fork after some tokens (`dynamic` does the same with a different cache size).
The Qwen models read a picture's transparent pixels over white.

| Mode | Encoder runs | VRAM cost | Fresh-image latency |
| --- | --- | --- | --- |
| `off` | none | none | |
| GPU number | sidecar `bin/basalt-vision` on that card | a slice of its expert cache | GPU encode |
| `dynamic` | inside the engine, on the main GPU | none at rest (some pinned RAM) | GPU encode |
| `cpu` | sidecar on the CPU | none | much slower |

`--vision-exe PATH` (config: `"vision-exe"` in a model entry) names the sidecar executable of a GPU-number or `cpu` mode; the
default is `basalt-vision` (with the engine's suffix, `.exe` on Windows) beside the engine binary.

Encoded pictures and videos are files in a `basalt-vision-*` folder in the temp directory. Between requests they take up to
`vision-cache-mib` (1 GiB). A server removes its folder when it ends. If it is killed, or its window is closed, the folder
stays, and the next start with vision removes it. A folder without a `.lock` file beside it, as older versions made them, is
never removed: delete it while no server runs.

`dynamic` borrows the cache's last slots per image and refills them afterwards, so the cache is identical after. On a
layer split (`gpu-mode split`) it lends the main card's slots and the later cards keep their own caches; the picture's rows
then go through the split prompt path. Hy4-flash reads images with `dynamic` only: its main-card expert slots go back for the request's pictures and fill again as after a
prompt. Gemma 4
reads images with `dynamic` only, from the room it keeps free beside its caches. Mistral 5 Nano reads images with `dynamic` only, from
the expert copies it lends while a picture is encoded. Muse Glimmer 1.5 30B reads images and video with `dynamic` only: the tower's
weights stay in page-locked RAM, and a request's pictures take the prompt path's buffers and the room it keeps free beside its caches. Which
images a request may name: [image sources](configuration/image-sources.md). An image may not sit in a system prompt.

## Video

With image input on, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 30B read video (DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4 and Mistral 5 Nano do not). A user message or a tool result names a video as it names an
image, from the same [sources](configuration/image-sources.md):

| API | Part |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`; llama.cpp's `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`, or a `url` source |

Frames are sampled as the model's own processor samples them: 2 a second, 4 to 768, evenly spaced, each the frame on screen at its time. A clip with fewer frames than that, as a slide show, is sampled by its pictures: each one that stays on screen fills a pair of samples while `max_frames` allows it (two that differ by no more than a clock's digits may share one). A part may set `fps` (up to 60)
and `max_frames` (4 to 768). All frames are scaled to one size so the whole video fits `video-max-tokens` (default the model's own
video budget, 12,288 image tokens for Qwen4-35B-A3B, else 8192), and each pair of frames is read as one picture with its time in the prompt.
Muse Glimmer reads video as Meta's vLLM port does: 2 frames a second (at most 600), each frame scaled to at most 256 cells of
56 pixels, and each 2 x 2 square of a frame pair's patches averaged (the release's video compression ratio of 4), so a pair is
at most 256 tokens; `video-max-tokens` does not apply to it. A clip that is stored turned, as a
phone's portrait clip is, is read upright. Audio is not read.

Decoding uses FFmpeg 6, 7, 8 or 9 from the machine ([platforms](platforms.md#ffmpeg-for-video)). At start the server prints
`video  on, FFmpeg 8 (...)`, or `video  off` with the reason, and then a video is refused with that reason. A video may be 1 GiB, in a container that holds the whole video (MP4/MOV,
Matroska/WebM, AVI, MPEG-PS/TS, Ogg, FLV, WMV, MXF, raw H.264/HEVC/AV1 and similar); playlists, manifests and scripts are refused.

Qwen3.8-Flash-Next's frames decode on the encoder's GPU with NVDEC (H.264, HEVC, AV1, VP9 and the older codecs FFmpeg's NVDEC takes); a stream NVDEC
refuses decodes on the CPU, with the same pixels. Qwen3.8-27B's frames always decode on the CPU. With `dynamic` the expert cache lends NVDEC the memory for the decode when no
reply is running; beside a running reply the video decodes on the CPU, and the reply keeps going
until the frames are encoded. Another question about the same video, in the same chat or a new one, starts from the video
already read.
