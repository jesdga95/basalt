# Using Basalt with llama-chat

`llama-chat`, the web chat app of llama.cpp, works with Basalt. With one model configured the chat app runs in
single-model mode. When multiple models are configured, the app runs in router mode, allowing users to
load and unload models, and see model load progress. Each [adapter entry](adapters.md) is a model of its own in
the app's model list, so one model with an adapter entry also runs the app in router mode.

## Serving llama-chat app

The llama-chat app consists of a set of static files. Serve the app's static files and Basalt's API from
a single address using Caddy as a web server and reverse proxy.

### Install app files

Use the llama-chat package `build` command to write the app's files to a folder named `llama-chat-ui`:

```bash
npx @ggml-org/llama-chat build --out llama-chat-ui
```

or, download and unpack the app's distribution tar file:

```bash
wget https://github.com/ggml-org/llama.cpp/releases/download/bXXXXX/llama-bXXXXX-ui.tar.gz
mkdir llama-chat-ui
tar --strip 1 -C llama-chat-ui -xvf llama-bXXXXX-ui.tar.gz
```

### Configure server

Create a `Caddyfile` config file to serve chat app's static files while forwarding all other paths to Basalt.
Place the `Caddyfile` next to the `llama-chat-ui` directory.

```caddyfile
:3000 {
	bind 127.0.0.1
	root * llama-chat-ui

	@app file {path} {path}/index.html
	handle @app {
		header Cross-Origin-Embedder-Policy credentialless
		header Cross-Origin-Opener-Policy same-origin
		file_server
	}

	handle {
		reverse_proxy 127.0.0.1:8080 {
			flush_interval -1
		}
	}
}
```

### Launch llama-chat

Start Basalt as usual, listening on port 8080:

```bash
basalt serve --model ...
```

Start Caddy to serve the chat app on port 3000:

```bash
caddy run
```

Open a browser to `http://127.0.0.1:3000` to access the app.

## Differences from llama-server

- **One model at a time by default:** Loading a new model unloads the current model or parks it in RAM.
  Requests wait while the new model loads. To keep several models loaded at once, set
  [`max-loaded-models`](models.md#several-models-loaded-at-once).
- **Unload while busy:** Attempting to unload a model that is answering a request returns a 409 error.
  Attempting to unload a model that a request is waiting for also returns a 409 error.
- **Cancelling a load:** A load can be cancelled in the app while the load is still waiting to start. For
  example, a load waits while another model finishes a request. When the load is cancelled, Basalt removes the
  load from the queue, and the model stays unloaded. After the model has started loading, cancelling fails with a
  409 error, and the model finishes loading. llama-server, by contrast, stops a model that is still loading.
- **Adapter entries share their base model's engine:** An adapter entry and its base model show the same
  status. Loading or unloading either one loads or unloads both, together with every other adapter entry on that
  model. Switching between them in the app swaps nothing.
- **Loads refused while paused or asleep:** While the server is paused with `POST /pause` or asleep after
  `POST /sleep`, loading a model fails with a 503 error, and the app shows the load as failed. A load that was
  already waiting for a running request when the server paused still goes ahead. Unloading still works. After
  `POST /wake`, models load again.
- **Loads and the queue limits:** A load waits in the same queue as chat requests. When
  [`max-queue`](models.md#queue-limits) is set and the queue is already full, loading a model fails with a 429
  error. A load that is waiting in the queue counts toward the `max-queue` limit, just as a waiting request does.
  [`queue-timeout`](models.md#queue-limits) does not apply to a waiting load. The app watches the status feed to
  see when the model is loaded, so the load keeps waiting until its turn comes.
- **No downloads or deletions:** Attempting to download or delete models fails with an error.
- **No resumable streams:** If the connection drops or the page is reloaded mid-reply, the app shows
  "Stream connection lost". To continue, send the prompt again.
- **No server tools:** Basalt offers no server-side tools to the app (similar to llama-server without the
  `--tools` option). The app's own tools (either built-in or configured via MCP servers) are available.
