# Mistral 5 Nano Preview

This port runs the text decoder, Pixtral image encoder and MTP drafter from
[NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
It uses one Blackwell card and mapped system RAM for the experts that fall outside VRAM.
The build id is `nemochonk`. See [building](../building.md) for toolchain setup.

## Build, pack and serve

From the repository root in a Visual Studio developer shell with Ninja and CUDA on PATH, run

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nemochonk -DBUILD_TESTING=ON
cmake --build build --target basalt python_env
.venv\Scripts\python tools\convert\convert.py --checkpoint D:\models\Nano --out Nano.basalt
bin\basalt.exe serve Nano.basalt --host 127.0.0.1 --port 8080 --max-context 32768 --prompt-cache 6 --conversation-cache-mib 768 --vision dynamic --spec 4
```

The checkpoint directory needs `params.json`, `tekken.json` and the complete consolidated safetensors.
Allow about 59 GiB for the output. The converter keeps the original adjacent E2M1 nibbles and linear
E8M0 scale planes in W1, W1-scale, W2, W2-scale order. It retains BF16 matrices and FP32 router biases.
The complete pack includes 30 vision layers, the merger, projector and the MTP layer. It skips
MXFP8 calibration scales. Pass `--no-vision` at conversion to omit the image encoder.
Earlier text-only packs still run with vision and speculation disabled.

| Runtime option | Effect |
|---|---|
| `--vision dynamic` | Stage the encoder in system RAM and process uploaded images on the GPU. |
| `--spec 0` | Use only the target decoder. Packs without an MTP layer use this automatically. |
| `--spec 2` to `--spec 4` | Propose up to one to three tokens and verify with the target. Packs with MTP default to 4. |
| `--kv bf16` | Use the default 10,240 bytes per token for target attention. |
| `--kv fp8` | Experimental E4M3 target KV and index cache, 5,280 bytes per token. |
| `--max-running N` | Interleave up to four independent sessions on one GPU. Each reserves its own context and state. |

Use OpenAI-style `image_url` content parts with base64 data URLs for local image requests.
The encoder merges 2×2 patches, inserts a learned row separator between lines and returns
the image positions to the decoder. The template supplies the final `[IMG_END]` token so
consecutive images have distinct spans. The encoder streams one layer at a time from RAM.
Video and audio inputs are unsupported.

The OpenAI-compatible endpoint is `/v1/chat/completions`. Use the id from `/v1/models`.
The chat dialect supports `low`, `high` and `max` reasoning effort. For a brief reply, Basalt's
`none` extension pre-fills an empty reasoning block. A short generation cap can otherwise expire
during reasoning. A minimal request is

```json
{
  "model": "NemoChonk-Nano-95B-A7B",
  "messages": [{"role": "user", "content": "Antworte nur mit dem Namen der deutschen Hauptstadt."}],
  "reasoning_effort": "none",
  "temperature": 0,
  "max_tokens": 12
}
```

## Decoder

The 72 sublayers form 40 mixer blocks. Each reads a learned combination of three residual streams.
There are 32 gated DeltaProduct mixers with three updates per token, and eight NoPE multi-query
attention mixers with a learned sparse index selecting up to 2,048 positions. Four blocks have
a dense feedforward layer. In 28 blocks the routed branch reads the pre-mixer streams and the
shared expert reads the post-mixer streams. Ten of 512 experts work in a 768-channel latent space.
The router adds balancing bias for selection and normalizes the original sigmoid scores.

Prompt ingestion processes up to 1,024 rows at a time. Basalt's multi-row BF16 projection kernels
share the dense weights across rows. The expert kernels group routed tokens by expert so a warp
can reuse the same packed weights. The causal convolution and GDP updates advance in order,
and each attention query sees only its prefix. Decode captures a CUDA graph per verification width and index capacity.

The packed experts run directly from either tier. An optional `--expert-profile` uses Basalt's
binary ranking with 28 routed-layer indices in execution order and 512 experts per layer.
Without a profile, slots start evenly distributed across the layers. Routing frequencies from
prompts and generation drive bounded swaps of cold device and popular mapped experts between
passes. Rankings decay with a half-life of 1,024 processed rows. The graph retains its address
table and routing choices stay unchanged. Counts are local to the running engine.

The active slot's checkpoints each contain about 30.2 MiB of recurrent state and convolution
history. KV and index rows stay on the card until a conversation is parked. Set
`--conversation-cache-mib` to allow a different conversation to displace it and resume later.
On an exact prompt repeat, the engine can restore all but the last token, which produces the
next logits. A new conversation resets the recurrent state at position zero.

The MTP drafter pairs each normalized target hidden state with the next token or image row.
It uses the target embeddings and output head and its own BF16 attention cache (1,280 extra
bytes per token). Verification keeps a snapshot of every possible accepted prefix of the
recurrent state. A rejection restores the accepted state and replaces speculative cache
positions as decoding continues. The target sampler still decides every emitted token.
Acceptance and speed depend on the prompt, sampling settings and expert placement.
The server uses Basalt's draft policy to choose the verification width from confidence,
observed acceptance and measured cost. It can prune the rest of the draft chain and verify
matching prompt suffixes. The one-shot CLI uses a fixed verification window.

Dense projections use Basalt's BF16-weight, FP32-input GEMV. Intermediates and recurrent state use
FP32. The target's eight attention layers use BF16 by default. The FP8 option uses power-of-two
scales per 128 values and also quantizes the sparse index queries. The trained limit of
1,048,576 positions requires 10 GiB of BF16 target cache alone. A full-context run is
unverified. Rounding and index selection can differ from the MXFP8/FP8 serving configuration in
[Mistral's implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia).

## Compare each layer

The diagnostic captures the three residual streams after every sublayer in token order.
Use a separate test environment with PyTorch, safetensors and mistral-common 2.0.0rc1.
The comparison reads the original checkpoint and selected PyTorch functions from a trusted checkout
of Mistral's reference at the revision linked above. It evaluates each layer on the recorded input,
including its own earlier prompt positions, and checks all six rows of logits. It measures local
errors. It does not measure accumulated drift or long-context quality.

```powershell
cmake --build build --target tokenizer_test nemochonk_experts_parity nemochonk_attention_parity nemochonk_checkpoint nemochonk_placement
build\nemochonk_experts_parity.exe
build\nemochonk_attention_parity.exe
build\nemochonk_checkpoint.exe
build\nemochonk_placement.exe
python tests\models\nemochonk\tekken_parity.py build\tokenizer_test.exe D:\models\Nano
New-Item -ItemType Directory -Force validation
bin\basalt.exe --model Nano.basalt --tokens "1,7164,201148,2761,20246,2764" --max-new 1 --greedy --diag-dump validation --diag-serial-prompt --diag-logits validation\logits.f32
python tests\models\nemochonk\layer_parity.py --checkpoint D:\models\Nano --reference D:\src\Mistral5-NemoChonk-Preview --dump validation
cmake --build build --target nemochonk_mtp_parity nemochonk_vision_parity
python tests\models\nemochonk\mtp_parity.py --exe build\nemochonk_mtp_parity.exe --checkpoint D:\models\Nano --reference D:\src\Mistral5-NemoChonk-Preview --dump validation
python tests\models\nemochonk\vision_parity.py build\nemochonk_vision_parity.exe D:\models\Nano Nano.basalt
python tests\models\nemochonk\verify_windows.py --engine bin\basalt.exe --model Nano.basalt --logs validation\windows
```

The six ids encode a beginning-of-sequence token followed by “Die Hauptstadt von Deutschland ist”.
To compare prompt ingestion with serial decode, repeat the engine command with a separate
diagnostic directory and omit `--diag-serial-prompt`. Compare the two `nemochonk.f32` files
and the final 262,144 floats of the logit files. The isolated attention test checks batches
crossing the 2,048-key sparse selection boundary using synthetic projections.
The image test additionally needs Pillow, NumPy and opencv-python-headless.
The window test loads the model three times, comparing generated token IDs and their log
probabilities with plain decode, MTP and four interleaved slots. It checks both accepted and
rejected draft suffixes. Use `--kv fp8` on this test to exercise the experimental cache.

## Test tool calls

With the server running, use the live HTTP test. It checks a forced function, required and
optional calls, an invalid function, streamed Unicode and nested argument objects, parallel
calls, and two sequential lookups with results. It also checks the Responses and Anthropic
Messages endpoints. The only tools in the test are in-memory fixtures.

```powershell
python tests\models\nemochonk\tool_roundtrip.py --base http://127.0.0.1:8080/v1
```

## Benchmark

Use the native Tekken fixtures for conversation, structured output, prose and prompt reading.
The available text is tokenized with Tekken, so the actual prompt length can differ from the
requested depth. Compare runs with the same seed and report actual token counts.

```powershell
cmake --build build --target basalt-bench
bin\basalt-bench.exe --model Nano.basalt --fixtures data\bench\nemochonk --spec 0 --seed 7 -r 1 -t 'conv,struct,prose' -p 16384 -o json
bin\basalt-bench.exe --model Nano.basalt --fixtures data\bench\nemochonk --spec 4 --seed 7 -r 1 -t 'conv,struct,prose' -p 16384 -o json
```
