# TLS

`--tls` chooses how the server serves: `off` (the default) serves plain HTTP, `on` serves HTTPS with the certificate of
`--tls-cert` and `--tls-key`, and `auto` makes and reuses a self-signed one. Giving `--tls-cert` and `--tls-key` turns
TLS on without `--tls`. The listeners require TLS 1.2 or newer; with `--web-port` both the API listener and the page
listener serve HTTPS.

```sh
bin/basalt serve MODEL.basalt --tls auto
bin/basalt serve MODEL.basalt --tls-cert fullchain.pem --tls-key privkey.pem
```

## `--tls auto`

`auto` makes a self-signed certificate and reuses it: an ECDSA P-256 key pair, `cert.pem` and `key.pem`, cached under
`~/.cache/basalt/tls`. The certificate names `localhost`, `127.0.0.1`, `::1`, the machine's hostname, the addresses of
`--host`, `--web-host` and `--allowed-host`, and the machine's LAN addresses. It is made again when a needed name is
missing or when it expires within 7 days, so the next start renews an expiring certificate.

It is self-signed, so a client that does not trust it names the file itself:

```sh
curl --cacert ~/.cache/basalt/tls/cert.pem https://127.0.0.1:8080/health
```

## `--tls-cert FILE --tls-key FILE`

A certificate of your own: `--tls-cert` is a PEM certificate chain, the leaf first, and `--tls-key` its private key,
unencrypted. Both go on the command line or under `"server"` in `basalt_config.json`:

```json
{ "server": { "tls-cert": "fullchain.pem", "tls-key": "privkey.pem" } }
```

A relative path resolves against the directory of the command line for a flag given there, and against the directory
of the config file for one given in it. Giving both turns TLS on without `--tls`; `--tls auto` or `--tls off` on the
command line overrides whatever the config file says.

`basalt doctor` checks the TLS settings before the server starts: the certificate and key load, or the `auto` cache
folder is writable. The check is left out when TLS is off.