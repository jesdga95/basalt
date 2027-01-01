# Server configuration

Back to [Configuration reference](index.md).

## Server

Command line `--name`; the Where column says which config block takes it.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `model` | entry only | path | required | The `.basalt` file: weights, tokenizer, chat template, drafter, vision projector and default sampling. |
| `alias` | entry only | string | name in the file | The model name the API reports. |
| `host` | server | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network; never without `api-key`. |
| `port` | server | integer | `8080` | TCP port. |
| `pool-spread` | server | switch | off | In request pools, route requests without a session ID by load first (a replica with room and no prompt read first), with prompt-prefix matching as the tie-break. |
| `listen-fd` | server | integer | none | Serve on the listening TCP socket open on this descriptor (systemd socket activation passes `3`) instead of binding `host` and `port`. Anything else stops the start. `web-port` still binds its own port. Linux only. |
| `web-host` | server | address | `127.0.0.1` | The page's listen address. Needs `web-port`. |
| `web-port` | server | integer, not `port` | none (one port) | The page's own port. The page, its data, `/status` and the model controls listen on `web-host`/`web-port` and the client APIs (`/v1/*`, Anthropic, Kobold, `/metrics`) on `host`/`port`; each answers 404 for the other's routes, `/health` answers on both, and `api-key` guards both. Omitted: one port serves everything. [running](../running.md#the-page-on-its-own-port---web-port) |
| `api-key` | command line | string | none | Require this key on `/v1/*` (`Authorization: Bearer` or `x-api-key`). Command line only. |
| `api-key-file` | command line | path | none | Read that key from the first line of this file, which keeps it out of the process list. Not with `api-key`. Command line only. |
| `allowed-host` | server | string, repeatable | none | Also answer to this `Host` name; `"*"` turns the check off. |
| `cors-origin` | server | string, repeatable | none | Let web pages from this origin call `/v1/*`. |
| `max-output-tokens` | entry or engine | integer | `0` | Cap generated tokens per request or streaming input chunk. An unset limit uses the smaller of this ceiling and the remaining context. Zero disables the ceiling. |
| `fit-max-tokens` | entry or engine | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `open` | server | switch | off | Open the web page when ready. |
| `lazy` | server | switch | off | Start unloaded; load on the first request. Drops a sidecar encoder. |
| `idle-unload` | entry or engine | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `idle-sleep` | entry or engine | seconds | off | Sleep after this long idle: VRAM freed, RAM kept, wake in seconds. Linux only. [running](../running.md#sleep---idle-sleep) |
| `model-cache-mib` | server | MiB | off | Park a model the router switches away from in RAM, up to this many MiB over all parked models (least recently used out first), so switching back is a RAM copy and not an SSD load. Several models and Linux only. [models](models.md#parking-models-in-ram) |
| `max-loaded-models` | server | integer, at least 1 | `1` | The most models loaded at once. A request for a loaded model runs at once; one for another model loads it, first ending the models on its cards and, with the count full, the least recently used idle one. Two loaded models never share a card. [models](models.md#several-models-loaded-at-once) |
| `max-queue` | server | integer | off | The most requests waiting for their model's turn; one more gets a 429 with `Retry-After`. [models](models.md#queue-limits) |
| `queue-timeout` | server | seconds | off | The longest a request waits for its model's turn; then it gets a 503 with `Retry-After`. [models](models.md#queue-limits) |
| `min-free-vram-mib` | entry or engine | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `grammar` | entry or engine | switch (`--no-grammar`) | on | Hold tool calls and JSON formats (`json_object`, `json_schema`) to their schema inside the engine. Without it, other JSON formats are refused with 400. |
| `script-filter` | entry or engine | `off`, `auto`, `ban-cjk`, `ban-latin` | off | Suppress cross-lingual script leakage (CJK, Hangul, Kana, Cyrillic, Thai, Arabic, Hebrew, Devanagari) in `--serve` without touching the unhit hot path (hits incur one masked redraw): `auto` applies a `-10` logit penalty on scripts absent from the system/last user turn with adaptive unlock. If the chat template puts the last user’s text directly after the turn marker or user role, a leading English instruction such as `Translate this sentence into Japanese.` also allows the target script from the first token. Recognised targets are Japanese, Chinese, Korean, Russian, Thai, Arabic, Hebrew and Hindi. `ban-cjk` hard-bans (`-inf`) CJK/Hangul even on Chinese/Korean prompts; `ban-latin` keeps Latin inside code spans and fences. Overridable per request via `script_filter`. |
| `max-payload-mib` | server | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `health-loading` | server | `200` or `503` | `200` | The answer of `GET /health` while a model loads (the start-up load, a swap, a wake): `200` answers 200 with `"loaded": false` and the load's percent; `503` answers 503 with the same fields plus `progress` (0..1) and `message`, for a proxy in front that takes any 200 as ready. |
| `debug` | server | switch | off | One log line per request, and the raw model text. |
| `request-lines` | server | switch | off | Echo the per-request summary on stdout. |
| `log-colors` | server | auto, on, or off | `auto` | ANSI colors in the server console log: `auto` colors a terminal unless `TERM=dumb` or `NO_COLOR` is set, `on` always colors, and `off` turns colors off. Overrides `BASALT_LOG_COLORS`. |
| `gbnf-grammar` | server | `on`, `off` | off | `on`: a request on any generation API may hold its text to its own `grammar` (GBNF) or `grammar_schema` (a JSON schema); off: such a request gets a 400. The grammar of tools and response formats is `grammar`'s either way. [sampling](sampling.md#the-optional-samplers-and-raw-grammars) |
| `more-samplers` | server | `on`, `off` | off | `on`: a request may set `tfs`, `typical`, `top_a`, `xtc_*`, `dynatemp_*` and `smoothing_*` (they need `top_k` 1 to 64); off: such a request gets a 400. [sampling](sampling.md#the-optional-samplers-and-raw-grammars) |
| `session-headers` | server | comma-separated header names | none | HTTP headers read first for a request's session id, before the built-in list (`x-opencode-session-id`, `x-session-id`, `x-claude-code-session-id` and others); the request body's `session_id` comes last. The id picks the slot that keeps the conversation. |
| `force-call-on-reopen` | server | switch | off | For a model that thinks in blocks: when tools are offered and it opens a second thinking block before saying anything or calling a tool, close the block and force a call, as `tool_choice` `required` would. Off: the model decides. |
| `temperature`, `top-p`, `top-k`, `min-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `penalty-last-n`, `seed` | entry or engine | number (`top-k`, `penalty-last-n`, `seed`: integer) | the model file's `sampling`, else the engine's | Default for a request that leaves the field out. See [sampling](sampling.md). |
| `tfs`, `typical`, `top-a`, `xtc-threshold`, `xtc-probability`, `dynatemp-min`, `dynatemp-max`, `dynatemp-exponent`, `smoothing-factor`, `smoothing-curve` | server | number | the model file's `sampling`, else off | Default for a request that leaves the field out; needs `more-samplers` `on` when it switches the sampler on. Ranges: [sampling](sampling.md). |
| `thinking-temperature` | server | number >= 0 | the model file's `sampling`, else off | Default `thinking_temperature` for a request that leaves it out: the thinking block's temperature; `temperature` applies after `</think>`. See [sampling](sampling.md). |
| `reasoning-effort` | entry or engine | `none`, `low`, `medium`, `high`, `xhigh` or `max` | unset (the template's default) | Reasoning effort for requests that name no effort, thinking switch or budget. See [sampling](sampling.md). |
| `terse` | entry or engine | switch | off | Append the Qwen Sharp terse block to the prompt of a request that sets no `chat_template_kwargs.terse`; a request's own value wins. Qwen4 only. See [sampling](sampling.md). |
| `reasoning-budget-tokens` | entry or engine | integer | `0` | Thinking budget for requests that name none. A request's own value wins. |
| `reasoning-wrap-up` | entry or engine | `model` or `bare` | `model` | At the thinking budget, `bare` writes only the closing marker. `model` adds the model's wrap-up sentence if available and it fits. See [sampling](sampling.md#thinking). |
| `thinking-loop-tokens` | entry or engine | integer | `256` | End thinking when one token repeats this many times in a row, or a passage of up to 64 tokens repeats word for word over this many tokens, at least 8 times; `0` turns it off. |
| `thinking-max-codeblocks` | entry or engine | integer | `0` | End thinking once it completes this many fenced code blocks (` ``` `); `0` turns it off (e.g. `6` to `8`). |
| `answer-room` | entry or engine | `auto` or integer | `auto` | Output tokens kept for closing the thinking and the answer: `auto`, or a fixed number (`0`: none). See [sampling](sampling.md#thinking). |
| `config` | command line | path | none | The config file. Command line only. |
| `totals-file` | server | path, `none` or `off` | `<config>.totals.json` next to the config; with several models `<config>.totals.<model>.json` (the model's name lowercased, letters, digits and dots) | File that keeps the request and token counts across restarts. `none` or `off`: not kept. With no config file and no `totals-file`, the counts are not kept either. |
| `totals-reset` | server | switch | off | Start the totals fresh: the current file moves to `.prev.json`. |
| `cost-in`, `cost-out` | server | USD per million tokens, at least 0 | `0` | Price of a million input and output tokens, for the dollar figure in the totals. |
| `cost-cache-write`, `cost-cache-hit` | server | USD per million tokens, at least 0 | `cost-in` | Price of a million new (written) and reused (cache-hit) input tokens. A price given on the command line wins over the one saved in the totals file; `POST /api/pricing` changes them while the server runs. |
| `mock-engine` | server | switch | off | Run a scripted engine instead of a model, for clients and tests; `model` is not needed. |
| `script` | server | string, repeatable | a short greeting | The mock engine's answers, in turn; the last one repeats. |
| `tokenizer` | server | directory | `pack/full/tokenizer` | The mock engine's tokenizer (a byte tokenizer if absent). |

### JSON Schema patterns

The grammar converter supports a subset of regular expressions, anchored with `^` and `$`; a string
field's `pattern` becomes a GBNF rule the model must satisfy. Supported: literal text, `.`,
character classes with ranges and negation (`[a-z]`, `[^0-9]`), the shorthand classes `\d` (`[0-9]`),
`\D`, `\w` (`[A-Za-z0-9_]`), `\W`, `\s` (the ASCII whitespace: space, tab, LF, VT, FF, CR) and `\S`,
groups `(...)` and `(?:...)`, alternation `|`, and the quantifiers `*`, `+`, `?`, `{m,n}` (a trailing
`?` is accepted and, the match being anchored, does not change which strings pass). The escapes
`\n`, `\t`, `\r`, `\\`, `\"`, `\[`, `\]`, `\-`, `\xNN`, `\uNNNN` and `\UNNNNNNNN` name the character
they spell. A shorthand also works inside a class (`[\d]` is `[0-9]`).

The pattern matches the decoded string value; the grammar rule matches its JSON encoding. Printable
characters appear raw; `"`, `\` and the control characters appear as their JSON escapes (`\"`, `\\`,
`\t`, `\n`, `\r`, `\f`, `\b`, and `\u00xx` for the control characters without a short escape). A
pattern string therefore always stays inside its quotes and always decodes to valid JSON: `.` and
negated classes cannot swallow the closing quote or a separator, and a raw control byte can never
appear inside the string.

Not supported: the word-boundary assertions `\b` and `\B`, the lookaround forms `(?=`, `(?!`, `(?<=`
and `(?<!`, an anchor inside the pattern, an unanchored pattern, and a negated shorthand (`\D`, `\W`,
`\S`) inside a character class.

If the converter meets a pattern outside this subset it accepts any string for that field and logs a
warning once per grammar (`basalt grammar: warning: unsupported JSON Schema pattern ...`). The request
can still succeed, so a 200 response is not evidence the pattern was enforced. Validate the result in
your application if you rely on the pattern.

### Allowed tools in Responses requests

`/v1/responses` accepts `tool_choice` with `type: "allowed_tools"` and `mode: "auto"` or `"required"`.
List names and types of function or custom tools declared in the same request. For a tool in a
namespace, supply its `namespace` alongside its `name`. The server offers only these tools to the model.
