# Release manifest

Every release carries `release.json`, a manifest of what was built, and `release.json.minisig`, its [minisign](https://jedisct1.github.io/minisign/)
signature. A program that downloads Basalt (the Desktop Manager, an installer script) checks the signature first and the SHA-256 of each archive
against the manifest second, so a file that was swapped on the release page or in transit is refused.

## Format

```json
{
  "schema": 1,
  "version": "0.7.4",
  "tag": "v0.7.4",
  "commit": "<40 hex digits>",
  "cuda_version": "13.0.2",
  "min_driver": 580,
  "assets": [
    {"name": "basalt-v0.7.4-linux-x64.tar.gz", "platform": "linux-x64", "size": 123456789,
     "sha256": "<64 hex digits>", "cuda_version": "13.0.2"}
  ]
}
```

- `schema` is the version of this format; a reader refuses a number it does not know.
- `version`, `tag` and `commit` name the release; `commit` is the commit the tag points to.
- `cuda_version` at the top is the CUDA toolkit the archives are built with; an asset's own `cuda_version` names the toolkit of a
  platform that uses another one.
- `min_driver` is the lowest NVIDIA driver release (the major number, as in 580.xx) the archives run on.
- `assets` has one entry per archive attached to the release, the manifest and signature excluded. `size` is in bytes.

`tools/release_manifest.py` writes the file from the folder of archives; `.github/workflows/release.yml` runs it and signs the result.

## Signature

The signature is made in the release workflow with the secret `BASALT_SIGN_KEY`, the contents of a minisign secret key file
(made with `minisign -G`, without a password). Without that secret a `v*` tag fails the workflow's manifest step, so no release is
published unsigned; any other ref skips signing and attaches no manifest.

Verify with the public key:

```
minisign -Vm release.json -P <public key>
```

The public key is pinned here and in the programs that verify:

    TODO(Jay): create the key pair, store the secret key as the repository secret BASALT_SIGN_KEY, and paste the public key (the line
    starting RW) here.

A key is replaced by a new release of the programs that pin it; an old release stays verifiable with the key it was signed with.
