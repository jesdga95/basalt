# The web console

The server's address opens the console. The live numbers and the tabs are on [the stats page](running.md#the-stats-page);
this page covers the rest: the top bar, the chat, Salty, the Benchmark, the Share card, pricing and totals and the Requests
page. With `--web-port`, the console and the Requests page answer on the page's own port, not the API's
([its own port](running.md#the-page-on-its-own-port---web-port)).

## The top bar

From the left: the version, the two pages (Console and Requests, with a count of the requests running), the model control, then
the icons: Chat, Share, the cogwheel and the `...` menu.

- **The model control** names the model, with its state as the colour of its outline; its menu lists every configured model with a power icon (load or
  unload) and, on a base model's row, a sleep icon ([start-up](running.md#start-up)). Adapter rows show an `adapter` label in
  place of the power and sleep icons: they share their base model's engine. Each row has a facts line, the context, the cards and an icon
  for image or video input, with the KV type and slots in its tooltip; click the name to copy it. Unload and Sleep are off, with
  the reason, while the model has a request running or queued. With several loaded, the control counts them.
- **The cogwheel** opens the [config editor](#the-config-editor). A yellow arrow beside it says that the config file sets something
  the server did not start with; it goes with the next restart, or when the file is changed back.
- **`...`:** the server's address, with a copy button, Show Salty (he stands in the [chat](#salty)), and the language, one of the
  console's languages. The choice changes every label, the chat's included, and nothing the model reads.
- **The API key:** a server started with `api-key` shows a lock screen until the key is pasted; the console keeps it for the
  browser tab and sends it in the `Authorization` header, never in the address.

The footer has the totals (below) and a heart that opens Support Basalt: the project's sponsorship links, and a community
benchmark run as the way to help without money. It never opens by itself.

## The chat

Chat in the top bar opens a drawer on the right, a test bench for the loaded model: one conversation, streamed from
`POST /v1/chat/completions`. Enter sends, Shift+Enter starts a new line, Stop ends a reply, `+` starts a new chat and Escape
closes the drawer. The conversation and both toggles are kept for the browser tab, so a reload keeps them and a new tab starts
fresh.

- **Thinking on or off:** sends `enable_thinking` to the chat template; off also sends `reasoning_effort: "none"`. A reply's
  thinking folds into a Thinking row above the answer.
- **Salty on or off:** the console's assistant (below). Off, a request carries no system message and no tools, only the
  conversation's user and assistant text.
- **Reply statistics:** when the server reports the prompt size, the line under the reply shows input and output tokens
  for the last request, alongside the generation rate and time to first token.
- **The context meter:** `~used / context`, a rough estimate from the characters of the conversation, the draft and, with
  Salty on, his prompt and tools.
- **Several models loaded:** the header is a menu of them. The chat talks to the one picked while it stays loaded, else the
  first one loaded and awake; an asleep model wakes for the request, and a model parked in RAM is not offered.
- Each reply ends with its tokens, decode rate and time to first token.

## Salty

Salty is the assistant built into the console: a little basalt wizard, a hexagonal stone with lava in its cracks, a
rune-banded hat and a crystal staff, who reads the running server and these docs before he answers.
His greeting calls him a Hexpert: a wizard's expert in hexes, and in hexagons, the shape basalt columns cool into. Ask him why a model is slow, which settings fit your cards, which KV type buys a longer context, or what a flag does.

He runs on the loaded model itself, so he is as good as that model is at calling tools. He has four, and none of them
writes anything:

- **`live_state`:** the server as the console sees it now. The version and commit; each GPU with its VRAM used and how much
  of it is experts and KV cache; every configured model with its status (loaded, asleep, parked in RAM, unloaded, failed), its
  cards, context, slots and own decode rate; the model the chat talks to; the shown model's context and slots, recent and best
  decode and prefill, the last prompt and its cache hit, and where the last request's expert lookups were served (VRAM, a
  peer card, CPU and RAM, the SSD); the last Benchmark run in this tab; and the `--config` file as written and the command line,
  with the value of every secret hidden (`GET /api/salty/config`), the machine's cards, in use or not, and the model files beside yours that the config does not use.
- **`search_docs`:** the best-matching sections of `docs/` for a query, each with a short snippet (`GET /api/docs/search?q=`). A
  section needs one of the words; one that matches more of them, or matches in its heading or file name, ranks first.
- **`read_doc`:** one page, or the section under one heading (`GET /api/docs/read?path=&section=`); a long one is cut.
- **`suggest_config`:** a change to one block of the config file, a model entry, `engine` or `server`, shown to you as a card
  ([below](#changing-the-config)).

His prompt has him check `live_state` before he answers about this server, its model or its speed, and search the docs before
he explains a feature or suggests a setting, never from memory. A config change comes as a card, never as JSON in the
answer. If the tools do not show it, he says he
does not know.

What he does not do: apply a change, load or unload a model, read the console log, or see other requests' text. He suggests;
you apply.

He gets a fixed number of rounds of tool calls per question, and calls several tools in a round when he can. After the last
round the request offers no tools and asks him to answer from what he has; a call he still writes is shown as text. His tool
calls fold into a Worked row above the answer, each with its argument and, opened, its result.

With Salty on, the header reads `Salty on · ~N tokens`: what his prompt and tools add to every request. He needs the `docs/`
folder the server ships beside `serve/`; without it his toggle is off and says why.

He stands on the chat's message field and shows what goes on there: thinking, reading the docs, writing, a change that waits for Apply.
In an empty chat with Salty on he has a tip in a bubble, the next one on a click. Drag him to another place; right click or hold him to
hide him, and Show Salty in the `...` menu brings him back.

### Changing the config

Ask for a change ("use both cards", "give Mistral more context") and the answer ends with a card, one per
block: the settings that change, old and new, and Apply. Its tooltip names the model, or the `engine` or `server` block, it
is for, and Salty says it in his answer. Apply opens the change in the [config editor](#the-config-editor), marked in its place in
the file, and nothing is written until you press Save there.

- **What Save does:** the server makes the edit in the file itself, so comments, order and formatting stay, after the checks a
  start makes. If the file changed since the card was drawn, the card and the editor show the change against the new file and wait for another press.
- **When it takes effect:** at the server's next start. The file is read at start only; unloading, loading, sleeping or waking a
  model keeps the settings the server started with. A flag on the command line wins over the file, and the card says so.
- **Going back:** the file from before is kept beside it as `basalt_config.prev.json` (the config's name with `.prev.json`), with the
  same permissions. Several changes in a row keep the version from before the first of them, and an edit you make by hand in
  between is what the next change keeps. If the server does not start with a change, put that file back.
- **What can change:** every setting of a model or of `engine`, the models themselves (add one, from the model files beside
  yours or a path you give; rename, move to another file, remove) and the ordinary `server` settings. A value has to be of the
  setting's kind, a card has to be one the machine has, and a wrong name is answered with the closest real one.
- **What Salty can't change:** who may use the server (API keys, hosts, CORS, image access), programs, files that get written
  over, and debug or diagnostic flags: the flags marked `by_hand` in `data/flags.toml`. He tells you where to set those
  yourself. An API key's value is hidden from him too.
- **Who can apply a change:** the server's own page only. With an [API key](configuration/index.md#server), whoever has the key. **Without one,
  everybody on the same private network can change these settings**, from a browser that opens the server by its address or a
  name it answers to. From a public address or through a reverse proxy the card shows the lines to paste instead. A proxy, a
  port forward or a container network that hides the real client makes a visitor from the internet look like one of the
  network: give a server that is reachable from outside an API key.
- **No config file, or one the server cannot write:** the card shows what to add to the command line or the file.

The page calls `POST /api/salty/propose` (`target`, `changes` or `remove`; writes nothing) and `POST /api/salty/save` (the same and the
`revision` the proposal named; 409 when the file is another one by now).

## The config editor

The cogwheel in the top bar opens the server's `--config` file as text, over the console. A change is marked where it is made: the
new line with a `+`, the old one dim above it. Save writes the file, and the line beside it says how
things stand. The X, Escape or a click outside closes the editor, after a question when there is an unsaved edit.

- **Checks while you type:** the ones a start makes, each with its line, and the closest real name for an unknown key. The editor
  also flags a repeated key in a block or at the top of the file, such as a second `models` list. Key names complete as you type
  them. Save is off while something is wrong.
- **Salty's changes:** Apply on his card opens the file with his lines marked, beside the chat where the window has room for both.
  Save writes them. Closing leaves the file as it is and the card in the chat. With an unsaved edit in the editor his change is
  put on that, and Save writes both.
- **The file changed meanwhile:** an unsaved edit is put on the new file. Where both changed the same lines, you pick which to
  keep. A save never writes over a file you have not seen.
- **Saving:** the file from before is kept as `basalt_config.prev.json`, by the same rule as [above](#changing-the-config), and the
  server uses the new one at its next start.
- **Who can edit:** whoever can apply Salty's changes. What Salty can't change, the flags marked `by_hand` in
  `data/flags.toml`, changes only in a browser on the server's own machine: who may use the server, programs, files that get
  written over, debug and diagnostic flags. A browser that may not edit sees the settings without the comments. A value that
  may be a secret shows as dots, and a save keeps it.
- **On a phone** the editor shows the file and applies Salty's changes; typing needs a wider screen.

The page calls `POST /api/config/read`, `check`, `merge` and `save`, all only from the server's own page.

## Benchmark

Share, then Benchmark, measures the loaded model's decode and prefill speed: fixed prompts, run once, with thinking off.

| Fixture | Prompt | Output |
| --- | --- | --- |
| Conversation | a technical explanation | decode rate, sampled |
| Structured JSON | a long JSON array | decode rate, greedy |
| Prose | an essay | decode rate, sampled |
| Prefill | a long fixed prompt and one question | the prompt read rate; the reply is a few tokens |

The order is fixed: the drafter's proposal width carries over from one request to the next, so a single fixture or another
order does not compare. The prefill prompt starts with a fresh nonce, so the prompt cache never serves it. The run needs an
idle server. A generation row reports decode tokens a second and, with a drafter, the acceptance and the tokens per
verify pass; rates come from the server's `timings`, else from the wall clock, and the panel says so.

It is one pass, a quick look at this machine. A number to publish comes from `basalt-bench`
([community runs](community.md)). The result stays with the tab; Salty's `live_state` includes it.

## Share card

Share in the top bar draws a share card, a PNG to post, of two kinds:

- **Best this session:** the best decode and best prefill since the server started, with the model, cards, CPU and engine
  build. It needs a loaded model with a measured speed.
- **Bench:** the Benchmark's results, with Run again.

Switch style flips a card to Salty's look, a trading card in one of his poses; he moves on screen and stands still in the image. Copy image needs HTTPS or `localhost`;
Download works anywhere. The card is always in English, whatever the console's language.

## Pricing and totals

The footer counts the work done: requests, prompt tokens and output tokens, and with prices set, what an API would have
charged for it. Its tooltip splits the prompt tokens into new and reused (from cache) and gives the time spent reading and
generating. A click opens Pricing and totals: type the API prices to compare against, in US dollars per million tokens
(input, output, and optionally cache write and cache hit), and the dialog shows the dollar figure as you type. Save keeps them.

The figure is new prompt tokens at the cache-write price, reused ones at the cache-hit price and output tokens at the output
price; an empty cache price charges like input, as an API without prompt caching would. It counts this server's tokens, so it
is what the same work would have cost at those prices, not a bill: roughly the money running it here saved against that API,
before the cost of the hardware and its power.

The counts and prices are kept in a totals file beside the config (with several models, one per model), so they survive
a restart; with no config file and no `totals-file` they last until the server stops. Reset totals starts the count fresh and keeps the old file
as `.prev.json`. The same prices can be set at start, where the command line wins over the saved ones, or changed with
`POST /api/pricing`. See the `cost-*` and `totals-*` [settings](configuration/index.md).

The pricing dialog keeps the model shown when you opened it, even if another model starts serving requests.
For `POST /api/pricing` and `POST /api/totals-reset`, the optional `model` field names the configured model whose
totals to change. Omitting it selects the model shown when the server handles the request.

If access to the totals file is denied, the server warns once and tries again after each completed request.
The next successful save includes the counts accumulated while the file was unavailable.

## The Requests page

Requests in the top bar (`/api-monitor`) is the request monitor: the recent API calls, with a count of those running. Pick one to
read it:

- **Read:** the conversation as sent, then the thinking, the answer and any tool calls, with a line for its timing (time to
  first token, how much of it went to reading the prompt, the tokens from cache, then the decode rate).
- **Tools:** the tools the request offered, with their parameters.
- **Request:** the body as it arrived.
- **Response:** the JSON body the server replied with; a streamed reply has one only if it failed, and its text is under Read.

Keys: `j`/`k` or the arrows step through the list, the number keys pick the view, `c` copies it, `/` filters by id, path or model.
All, Active and Errors filter the list. The server keeps each model's recent requests in memory until it restarts, long
fields cut; Clear all empties it.

While Mistral 5 is writing a tool call, `GET /api/monitor?id=…` can include a `pending_tool_call` in the active request's
details. It shows the tool `name` (up to 240 characters) and the last 2,048 characters of `arguments`. When `truncated`
is true, the beginning of the arguments is missing. This text is **unvalidated** (`unvalidated: true`) and may be
incomplete or rejected. Never execute it. The preview disappears when the call ends and stays out of the request
list, history and client streams. Only validated calls enter `tool_calls`.

For sensitive requests, start `basalt serve` with `--no-request-monitor` or set `"request-monitor": false` in the
`server` section of the config file. The monitor skips capture for every model. The Requests page and `/api/monitor`
have no transcripts, and `/status` omits live text and tool names. Counts and timings remain available.

This setting only controls monitoring. Conversation caches, chat history and logs have separate settings.
Leave `--debug` off because it prints raw model output.
