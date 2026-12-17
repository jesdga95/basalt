# Control vectors

Qwen4 and Flash-Next. A control vector is a GGUF file of per-layer directions applied to the residual stream after
each steered layer's FFN write. Its settings are in the [configuration reference](index.md#control-vectors).

## Switching it per request

The server's `sampling.experimental_speed_projection` switches the vector for its requests: `false` runs a request as
the stock model, bit for bit when it runs alone or with drafting off (`spec` 0); in shared windows with drafting on,
its tokens can differ slightly. One engine has one switch, which every running slot shares. A split or a peer's prompt stage
keeps it on every card: each stage applies the vector to the steered layers it reads.

## Width

A direction one stream wide (`n_embd`) applies to each hyper-connection stream on its own. On Qwen4-35B-A3B a direction
of every stream's width (`n_embd` times the streams, 8,192) takes a token's streams as one vector, stream-major, with one
dot product for the whole token.

## GLP files

A [GLP](https://weightle.ss/spec/) file (a control vector GGUF with `glp.*` keys, spec version 1) is applied only as it
says: its `glp.mode` must be the `cvec-mode`, its hook point `residual_stream_post_layer`, rank 1, every direction F32,
unit length, one width, named `direction.N` with N from 1 in plain decimal (`direction.01` is refused) and matching
`glp.layer_ids_zero_based`, and `glp.content_sha256`, when present, must match. `glp.*` keys without
`glp.spec_version`, and keys of a later spec version (`glp.dir_scales`, `glp.clamp`, `glp.stream_convention`,
`probe.*` and the others), are refused. A project file is not merged with another vector, `cvec-dir single:L` is
refused (a file's `direction.N` applies at layer N only), and on Qwen4-35B-A3B a direction one stream wide (the
streams' mean in GLP) is refused. A file that breaks a rule does not start the engine.

`control-vector` without a scale takes the file's `glp.alpha_default`, which must be a finite number. A project file's
alpha is never folded into its directions: the stored unit directions apply as `h -= alpha (h.d) d`, and a negative
alpha keeps its sign. At alpha 0 no layer is steered, so no vector is loaded and the engine runs the stock model bit for
bit.

One exception to the spec is deliberate. A version 1 file whose directions are every stream's width and that has no
`glp.stream_convention` is read as the streams concatenated stream-major, the convention spec version 4 calls `concat`.
Version 4 asks for the key at that width; at `n_embd` times the streams the width has one meaning, and it is the one
the published Qwen4 files' producer states.

## The conversation disk store

A loaded vector is part of the identity of the conversation disk store (`conversation-cache-disk-mib`): conversations
stored under another vector, scale or layer range, or under none, are not read back. With every layer at strength 0 no
vector is loaded, and the store is the stock model's.
