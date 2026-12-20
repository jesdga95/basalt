# An MCP server for AI assistants

`tools/basalt_mcp.py` is an [MCP](https://modelcontextprotocol.io) server for the AI assistant you already use
(Claude Code, Claude Desktop, Cursor, VS Code, Codex, ...).  Add it once, then ask in plain words:

> "Is Basalt running?"  "Start Basalt."  "How busy is it?"  "How fast is it on this machine?"  "Why did it not start?"

The assistant calls the server's tools: they read the running server's `/health`, `/metrics` and `/v1/models`, send one
short request for a speed test, read the service's journal or log, start and stop the server, run `basalt doctor`, and
report the OpenAI and Anthropic addresses for connecting apps.  The API key is never printed.

It is one Python file that uses only the standard library (Python 3.10 or newer on 64-bit Windows or Linux), so it runs
before `uv sync` has made `.venv`.

This is not the same thing as the MCP tool schemas a request may carry (the model calling tools): this file is the other
direction — *your assistant* manages Basalt.  It also does not add tool calling to the web console's chat.

## Add it

The snippets below use `/path/to/basalt` (Linux) or `C:\path\to\basalt` (Windows) for the engine folder; that folder
holds `bin/basalt` (or `bin\basalt.exe`) and usually `basalt_config.json`.

### Claude Code

```bash
claude mcp add basalt -- python3 /path/to/basalt/tools/basalt_mcp.py \
  --home /path/to/basalt --api-key-file /home/you/basalt-api-key.txt --systemd-unit basalt-server
```

`--scope user` puts it in every project.  `/mcp` in Claude Code shows that it is connected.

### Claude Desktop

Settings > Developer > Edit Config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "basalt": {
      "command": "python3",
      "args": ["/path/to/basalt/tools/basalt_mcp.py",
               "--home", "/path/to/basalt",
               "--api-key-file", "/home/you/basalt-api-key.txt",
               "--systemd-unit", "basalt-server"]
    }
  }
}
```

Restart Claude Desktop after the change.

### Cursor

`~/.cursor/mcp.json` (every project) or `.cursor/mcp.json` (one project), same JSON as above under `"mcpServers"`.

### Any other client

Start `python3 tools/basalt_mcp.py` as a stdio MCP server; it answers JSON-RPC 2.0, one message per line, on stdin and
stdout (diagnostics go to stderr).

## Settings

Flags win over the environment; every setting also has an environment variable:

| Flag | Environment | Default | What it does |
| --- | --- | --- | --- |
| `--home DIR` | `BASALT_HOME` | the folder two levels above this file, else the current folder, when either has `bin/` | the engine folder with `bin/basalt` or `bin\basalt.exe` |
| `--config FILE` | `BASALT_CONFIG` | `<home>/basalt_config.json` | the config a started server reads |
| `--base-url URL` | `BASALT_BASE_URL` | `http://127.0.0.1:<server.port from the config, else 8080>` | the running server |
| `--api-key KEY` | `BASALT_API_KEY` | none | sent as a bearer token; never printed |
| `--api-key-file FILE` | `BASALT_API_KEY_FILE` | none | the key read from the file |
| `--systemd-unit NAME` | `BASALT_SYSTEMD_UNIT` | none | a systemd *user* unit that runs the server (Linux) |
| `--log-file FILE` | `BASALT_LOG_FILE` | `<state-dir>/server.log` | where a process this tool starts writes its output |
| `--state-dir DIR` | `BASALT_STATE_DIR` | `<home>/.basalt-mcp` | the pid and start time of a process this tool started |
| `--timeout SECONDS` | — | 15 | HTTP timeout for reads (a speed test waits at least 60 s) |

## Tools

| Tool | What it answers |
| --- | --- |
| `basalt_status` | model, load progress, active/total slots, queue, KV use, per-GPU memory, engine version |
| `basalt_models` | `/v1/models`: state, context, KV type and efforts per model |
| `basalt_health` | the raw `/health` answer |
| `basalt_speed_test` | one short request: completion tokens, wall time, the engine's own decode/prefill rates (thinking off by default; `thinking: true` lets the model think first) |
| `basalt_logs` | the tail of the configured unit's journal, or of the log file |
| `basalt_start` | starts the unit, or a background process from the engine folder with the config; waits for `/health` |
| `basalt_stop` | stops the unit, or the process this tool started (checked by pid and start time) |
| `basalt_doctor` | `bin/basalt doctor`: driver, CUDA libraries, cards, permissions |
| `basalt_connect_info` | the OpenAI and Anthropic addresses and the model name; never the key |

## Lifecycle: what start and stop touch

- **A systemd user unit is preferred.** With `--systemd-unit`, start and stop run `systemctl --user start|stop NAME`;
  the tool sets `XDG_RUNTIME_DIR` to `/run/user/<uid>` when the session has not.  A unit start is safe to repeat.
- **Without a unit**, `basalt_start` runs `bin/basalt serve --config <config>` (plus `--api-key-file` when one is
  configured) as a background process in the engine folder, appending its output to `--log-file`.  It records the pid
  *and the process start time* in the state dir.
- **Stop is bounded.** It ends only the recorded process (a recycled pid is not mistaken for it) or the configured
  unit.  A server started some other way is reported, not killed; stop it with the program that owns it.
- **Windows** has no systemd: use the background-process path, and point `--base-url` at a server you start yourself
  if you prefer its own launcher.

## Tests

```bash
python3 -m unittest tools/test_basalt_mcp.py
```

The tests use a local stub HTTP server: protocol handshake, tool list, each tool's formatting, the start command (no
process is launched), key handling, and the process identity check.