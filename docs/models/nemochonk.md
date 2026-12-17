# Mistral 5 Nano Preview

This port runs the text decoder from [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
It uses one Blackwell card, mapped system RAM for the experts that fall outside VRAM, and one active request.
The build id is `nemochonk`. See [building](../building.md) for toolchain setup.

## Build, pack and serve

From the repository root in a Visual Studio developer shell with Ninja and CUDA on PATH, run

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nemochonk -DBUILD_TESTING=ON
cmake --build build --target basalt python_env
.venv\Scripts\python tools\convert\convert.py --checkpoint D:\models\Nano --out Nano.basalt
bin\basalt.exe serve Nano.basalt --host 127.0.0.1 --port 8080 --max-context 8192
```

The checkpoint directory needs `params.json`, `tekken.json` and the complete consolidated safetensors.
Allow about 54 GiB for the output. The converter keeps the original adjacent E2M1 nibbles and linear
E8M0 scale planes in W1, W1-scale, W2, W2-scale order. It retains BF16 matrices and FP32 router biases.
The converter skips the auxiliary vision encoder, MTP weights and MXFP8 calibration scales.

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

The packed experts run directly from either tier. Placement is static for the session, with the
same number of device experts per layer. Prompt ingestion and decoding share a single-token
CUDA graph, so prompt cost grows with the number of input tokens. A new conversation resets the
recurrent state at position zero. This port has no speculative decoding or conversation snapshots.

Dense projections use Basalt's BF16-weight, FP32-input GEMV. Intermediates and recurrent state use
FP32. The eight KV and index caches use BF16, consuming 10 KiB per context position in total.
The trained limit of 1,048,576 positions requires 10 GiB of cache alone. A full-context run is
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
cmake --build build --target tokenizer_test nemochonk_experts_parity nemochonk_attention_parity
build\nemochonk_experts_parity.exe
build\nemochonk_attention_parity.exe
python tests\models\nemochonk\tekken_parity.py build\tokenizer_test.exe D:\models\Nano
New-Item -ItemType Directory -Force validation
bin\basalt.exe --model Nano.basalt --tokens "1,7164,201148,2761,20246,2764" --max-new 1 --greedy --diag-dump validation --diag-serial-prompt --diag-logits validation\logits.f32
python tests\models\nemochonk\layer_parity.py --checkpoint D:\models\Nano --reference D:\src\Mistral5-NemoChonk-Preview --dump validation
```

The six ids encode a beginning-of-sequence token followed by “Die Hauptstadt von Deutschland ist”.
The isolated attention test also checks sparse selection beyond 2,048 keys.
