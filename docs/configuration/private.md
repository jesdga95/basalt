# Private mode

By default the server keeps each model's last 100 requests in RAM for the request monitor (`/api-monitor`, `/api/monitor`): the
request body, the answer, the reasoning and the tool calls. `/status` shows the end of the answer being written, and the live
status names the tool being called. Every client with the API key can read them, so on a server shared by several clients each
one sees the others' requests.

`--private` (`"private": true` under `server`) keeps what requests and replies say out of everything the server shows or logs:

- The request monitor records nothing. `/api-monitor`, `/api/monitor` and `POST /api/monitor/clear` answer 404, and the
  console's top bar has no Requests link.
- `/status`, `/metrics`, `/api/state/stream` and the console carry figures only: no answer tail, no tool name.
- The log (`/api/logs` and the console) carries no client text: a request the engine refuses is logged without the reason, a
  document without its name, a reply retried for stray tool-call markup without the names in it, a failed request's stack
  trace without the exception's message. The client still gets the whole error.
- `--debug` logs requests and the model's raw text, so `--private` with `--debug` stops the start.

The prompt cache, the conversation cache and the KV cache work as before. They stay inside the engine (and in the model's cache
folder with `--conversation-cache-disk-mib`), and no endpoint returns them. `/health`, `/v1/models`, `/v1/status` and `/slots`
carry no request text in either mode.

The mode covers what the server exposes through its API and its log. Whoever can read the server process's memory or the
machine's files is outside it, and so are engine dump flags the operator turns on. Control endpoints (`/unload`, `/sleep`,
`/v1/answer_now`) keep working with the API key.
