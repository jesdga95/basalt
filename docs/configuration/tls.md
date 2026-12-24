# TLS

`--tls` serves over HTTPS instead of HTTP. TLS 1.2 or newer is required, and with `--web-port` both the API listener
and the page listener serve HTTPS.

`--tls-cert FILE` and `--tls-key FILE` name your own PEM certificate chain (the leaf certificate first) and unencrypted
private key. Giving both turns TLS on without `--tls`.

```sh
bin/basalt serve MODEL.basalt --tls-cert fullchain.pem --tls-key privkey.pem
```

## Config file

Both paths work under `"server"` in `basalt_config.json`. Relative paths resolve against the working directory for
command-line flags and against the config file's directory in it.

```json
{ "version": 2, "models": [{ "model": "model.basalt" }],
  "server": { "tls-cert": "tls/fullchain.pem", "tls-key": "tls/privkey.pem" } }
```

`--tls off` on the command line overrides a config file's TLS settings back to plain HTTP, and a command-line
`--tls-cert`/`--tls-key` pair overrides a config file's `tls: off`.

## Startup and validation

`basalt doctor` checks that the certificate and key load and that the key matches the certificate before the server
starts. The server reads both files at every start; keep the key file readable by the server's user alone.
