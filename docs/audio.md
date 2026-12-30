# Speech input

A single `.basalt` holds the language weights, optional vision projector and `audio/mmproj`.
Start it with `bin/basalt serve MODEL.basalt`. The server discovers speech per model. The first
recording verifies the audio section and maps it read-only. Refresh the server dependencies
with `uv sync` for MP3, FLAC, Ogg Vorbis and float WAV. PCM WAV uses Python's own reader.

## Build a model

The same audio projector works across these hosts. Each pack keeps its own tokenizer,
vision encoder and drafter. For a finished pack, add speech last, after any quantization or splicing.

| Host | Pack architecture | Vision source when building from weights |
| --- | --- | --- |
| [Flash Next](models/qwen38-flash-next.md) | `qwen4exp` | Matching vision GGUF |
| [Qwen4-35B-A3B](model-file/qwen4-35b-a3b.md) | `qwen4exp` | Qwen4 checkpoint |
| [NemoChonk / Mistral 5 Nano](models/mistral5.md) | `mistral5` | Pixtral in the consolidated release |
| [Muse Glimmer 1.5](models/museglimmer.md) | `museglimmer` | Glimmer vision tower |

Choose **one pair**. Supply local directories as `--tower ASR_DIR --head CTC_DIR`.
Keep the weights at their trained precision. Use the converter and server from the same checkout.

| Tower | Matching CTC head |
| --- | --- |
| [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B): safetensors with `thinker.audio_tower.*`, `vocab.json` | [qwen3-asr-ctc](https://huggingface.co/JazerJu/qwen3-asr-ctc): `ctc_head.safetensors`, `vocab_compact.json` |
| [GLM-ASR-Nano-2512](https://huggingface.co/zai-org/GLM-ASR-Nano-2512): safetensors with `audio_tower.*`, `tokenizer.json` | [glm-asr-ctc](https://huggingface.co/JazerJu/glm-asr-ctc): `ctc_head.safetensors`, `config.json`, `tokens-phase2.txt` |

Prefer Qwen for speech latency. GLM adds 675,046,912 parameters and computes 50 frames/s
with whole-clip attention versus Qwen's 13 frames/s with local windows. The pack contains
only the encoder, trained CTC head and token mapping from the chosen pair. Switching pairs
replaces the audio section. Both run only on audio requests.

**Existing Basalt model.** Keep the quantization, PLE, vision, draft weights and profile:

```sh
python3 tools/convert/patch_audio.py --checkpoint BASE.basalt --tower ASR_DIR --head CTC_DIR --out MODEL.basalt
```

To reuse an audio projector across packs, split the operation:

```sh
python3 tools/convert/patch_audio.py --tower ASR_DIR --head CTC_DIR --out AUDIO.gguf
python3 tools/convert/patch_audio.py --checkpoint BASE.basalt --audio AUDIO.gguf --out MODEL.basalt
```

For a split pack, pass part 1 as `BASE.basalt`. The result is a single new file. Allow space for
the entire model plus the projector. Copying verifies each retained section against its stored hash.

**Starting with a checkpoint.** Add `--audio AUDIO.gguf` to the standalone `convert.py --checkpoint`
command in the host's guide. For example:

```sh
python3 tools/convert/convert.py --checkpoint ./Mistral-5-Nano-Preview --audio AUDIO.gguf --out NEMO.basalt
```

**Optional Qwen4-Exp safetensors intermediate.** Add the tower and head as an indexed shard:

```sh
python3 tools/convert/patch_audio.py --checkpoint FLASH_DIR --tower ASR_DIR --head CTC_DIR --out PATCHED_DIR
python3 tools/convert/patch_audio.py --checkpoint PATCHED_DIR --out AUDIO.gguf
```

`PATCHED_DIR/model.safetensors.index.json` addresses every original tensor plus the
`basalt_audio.*` tensors in `basalt-audio.safetensors`. Treat both directories as immutable:
the original weight files are hard-linked where possible. Add `--copy` to make independent copies.
For the [NVFP4 checkpoint conversion](model-file.md), `--checkpoint PATCHED_DIR` picks up
the extra shard automatically:

```sh
python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint PATCHED_DIR --out MODEL.basalt
```

**Starting with a Qwen4-Exp GGUF.** For an external GSQ pipeline, quantize the original language
checkpoint as usual. Keep the acoustic tensors out of the language quantizer. Join them at pack time:

```sh
python3 tools/convert/convert.py --gguf FLASH-GSQ.gguf --mmproj VISION.gguf --audio AUDIO.gguf --out MODEL.basalt
```

Use `--no-vision` in place of `--mmproj VISION.gguf` for speech and text alone. To carry the
tower in an intermediate single-file GGUF as well:

```sh
python3 tools/convert/patch_audio.py --checkpoint FLASH-GSQ.gguf --audio PATCHED_DIR --out COMBINED.gguf
python3 tools/convert/convert.py --gguf COMBINED.gguf --mmproj VISION.gguf --out MODEL.basalt
```

## Use the audio API

Use the served name from `GET /v1/models` (look for `audio` in `architecture.input_modalities`).

```sh
bin/basalt serve MODEL.basalt
# In another terminal:
curl http://127.0.0.1:8080/v1/audio/transcriptions -F model=NAME -F file=@speech.wav
```

The response is `{"text":"..."}`. Add `-F response_format=text` for plain text. For JSON, send
`model`, `input_audio` as below and optionally `response_format`. Language detection is automatic.

### Long recordings and dictation

`POST /v1/audio/transcriptions` takes a completed recording up to **30 minutes and 25 MiB**
(subject to the server payload limit). Multipart accepts a file. JSON accepts
`input_audio: {"format":"wav","data":"BASE64"}` with `wav`, `mp3`, `flac` or `ogg` (Vorbis).
For a video, extract the audio first. An 11-minute mono 16 kHz PCM16 WAV is about 20 MiB.
Use FLAC or MP3 for longer recordings. The server runs the embedded tower only.

```sh
ffmpeg -i video.mp4 -map 0:a:0 -vn -ac 1 -ar 16000 -c:a pcm_s16le speech.wav
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=NAME -F file=@speech.wav -F response_format=verbose_json -o transcript.json
```

The result has `task`, full `text`, `duration` in seconds and `segments` with `id`, `start`,
`end` and `text`. Times are approximate, relative to the start of the uploaded audio.
Account for any offset between the first audio sample and the video timeline before seeking.
Concatenating segment text gives the full transcript.

For completed-file streaming, use JSON output and `stream=true`:

```sh
curl -fsSN http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=NAME -F file=@speech.wav -F stream=true
```

Each completed nonempty window emits a `transcript.text.delta` SSE event with `delta`.
The final `transcript.text.done` carries the entire `text`. Treat an error event or a
disconnect before `done` as an incomplete transcript. A short clip can produce just one
delta. The upload completes before processing starts; this is file streaming, separate
from [live microphone streaming](configuration/dictation.md) with automatic or manual turn boundaries.

- For **Voxtype** remote dictation, use the server root, the actual served model name,
  WAV and automatic language. Leave translation, initial prompts and vocabulary prompts off.
- For **OMP** use a dictation model of kind `stt`, API `openai-transcriptions`, base URL ending
  in `/v1` and the served ID. Select it in `modelRoles.dictation` and enable `stt.enabled`.
- `language` is an advisory hint. Recognition is automatic; no detected language is reported.
  The deterministic decoder accepts `temperature=0`, `chunking_strategy=auto`, and segment
  timestamps with `verbose_json`. Prompts, word timestamps and speaker labels require other
  capabilities and return a request error.

The reader limits decoded memory by resampling in blocks. For long inputs the server prefers
quiet cuts near 24 seconds. During continuous speech, adjacent windows share a second of
context on either side of the cut and discard emissions outside their own range. Only
`verbose_json` aligns the winning CTC sequence to frames, grouping emissions at pauses
and word boundaries. This is an estimate of speech timing, separate from trained voice
activity detection, speaker diarization or recognition of non-speech sounds.

### Inline chat audio

Use short recordings in user messages:

```json
{
  "model": "NAME",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Summarize this recording: "},
    {"type": "input_audio", "input_audio": {"format": "wav", "data": "BASE64"}}
  ]}]
}
```

Use this form with `/v1/chat/completions` or use `input` instead of `messages` with `/v1/responses`.
For `/v1/messages` and `/v1/messages/count_tokens`, the audio block is
`{"type":"audio","source":{"type":"base64","media_type":"audio/wav","data":"BASE64"}}`.
Inline formats are `wav` and `mp3`. Allow up to four user clips, 25 MiB combined before base64,
subject to the server request limit. Each clip is 0.1 to 30 seconds, mono or stereo, 8 to 96 kHz.
A busy encoder returns HTTP 429; retry after the active clip finishes.

To exercise prefill on the GPU, use a short, known recording and compare this reply with the
transcription above. Replace `NAME` with the actual served name:

```sh
python3 -c 'import base64, json, sys
data = base64.b64encode(open(sys.argv[1], "rb").read()).decode()
parts = [{"type": "text", "text": "Repeat the spoken words verbatim: "},
         {"type": "input_audio", "input_audio": {"format": "wav", "data": data}}]
print(json.dumps({"model": sys.argv[2], "messages": [{"role": "user", "content": parts}]}))' speech.wav NAME |
  curl --json @- http://127.0.0.1:8080/v1/chat/completions
```

## How the projection works

The in-process CPU encoder resamples to 16 kHz, computes 128 log-mel bands and runs the frozen
24-layer Qwen tower with its learned projection or the 32-layer GLM tower, then the matching
CTC head. GLM's Unicode labels validate the mapping; the original byte vocabulary preserves
characters split across labels. OpenBLAS defaults to four
threads for these short clips; set `OPENBLAS_NUM_THREADS` before starting Basalt to override it.

The decoder sums CTC paths with an eight-prefix beam. It maps donor BPE spellings to host token
rows byte by byte, including partial UTF-8 sequences. This preserves ordinary user tokens even
when the donor and host assign different IDs. The transcription API decodes the best sequence.

Chat sends host IDs directly. At uncertain positions it also sends a sparse distribution from
surviving hypotheses with the same token boundaries. For weights `p(i)` and the pack's own
embedding table `E`, prefill uses `sum(p(i) * E[i])`. Token history and Qwen's PLE use the best
sequence's IDs. Mistral copies the mixture to its three streams; Glimmer normalizes after mixing.
The request's embedding stream carries these rows after any image records. Cache keys include
the alternatives and probabilities. Text and single-candidate positions use normal lookup.

This is an experimental speech adapter. A trained CTC bridge supplies the alignment to language;
the acoustic tower alone projects into its original decoder's space. The bridge represents speech,
rather than speaker identity or sound effects. Names, noisy speech and languages outside the
head's training set can produce substantial transcription errors. Compare a known recording
through both routes before relying on it.
