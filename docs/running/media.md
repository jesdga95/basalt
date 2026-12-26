# Image and video input

## Vision: `--vision`

`--vision off | dynamic | cpu | <GPU number>` (config: `"vision"` in a model entry or in the top-level `engine`; not in `server`). The encoder is Basalt's own, and all modes give bitwise
identical embeddings. All of them read the projector in place from the model file's `vision/mmproj` section. The text can still
differ between modes: the sidecar's VRAM cost shrinks the expert cache, and which experts run on the GPU or the CPU shifts the
last bits of the logits, so a greedy answer can fork after some tokens (`dynamic` does the same with a different cache size).
The Qwen models read a picture's transparent pixels over white.

| Mode | Encoder runs | VRAM cost | Fresh-image latency |
| --- | --- | --- | --- |
| `off` | none | none | |
| GPU number | sidecar `bin/basalt-vision` on that card | a slice of its expert cache | GPU encode |
| `dynamic` | inside the engine, on the main GPU | none at rest (some pinned RAM) | GPU encode |
| `cpu` | sidecar on the CPU | none | much slower |

`--vision-exe PATH` (config: `"vision-exe"` in a model entry) names the sidecar executable of a GPU-number or `cpu` mode; the
default is `basalt-vision` (with the engine's suffix, `.exe` on Windows) beside the engine binary.

`dynamic` borrows the cache's last slots per image and refills them afterwards, so the cache is identical after. On a
layer split (`gpu-mode split`) it lends the main card's slots and the later cards keep their own caches; the picture's rows
then go through the split prompt path. Hy4-flash reads images with `dynamic` only: its main-card expert slots go back for the request's pictures and fill again as after a
prompt. Gemma 4 reads images with `dynamic` only, from the room it keeps free beside its caches; the E4B also reads
audio with it ([Gemma 4](../models/gemma4.md#video-and-audio)). Mistral 5 Nano reads images with `dynamic` only, from
the expert copies it lends while a picture is encoded. Muse Glimmer 1.5 30B reads images and video with `dynamic` only: the tower's
weights stay in page-locked RAM, and a request's pictures take the prompt path's buffers and the room it keeps free beside its caches. Which
images a request may name: [image sources](../configuration/image-sources.md). An image may not sit in a system prompt.

## Video

With image input on, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Muse Glimmer 1.5 30B and Gemma 4 E4B read video (DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, the other Gemma 4 sizes and Mistral 5 Nano do not). A user message or a tool result names a video as it names an
image, from the same [sources](../configuration/image-sources.md):

| API | Part |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`; llama.cpp's `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`, or a `url` source |

Frames are sampled as the model's own processor samples them: 2 a second, 4 to 768, evenly spaced, each the frame on screen at its time. A part may set `fps` (up to 60)
and `max_frames` (4 to 768). All frames are scaled to one size so the whole video fits `video-max-tokens` (default the model's own
video budget, 12,288 image tokens for Qwen4-35B-A3B, else 8192), and each pair of frames is read as one picture with its time in the prompt.
Muse Glimmer reads video as Meta's vLLM port does: 2 frames a second (at most 600), each frame scaled to at most 256 cells of
56 pixels, and each 2 x 2 square of a frame pair's patches averaged (the release's video compression ratio of 4), so a pair is
at most 256 tokens; `video-max-tokens` does not apply to it. Gemma 4 E4B reads at most 32 frames, each on its own, and
`video-max-tokens` does not apply to it either ([Gemma 4](../models/gemma4.md#video-and-audio)). A clip that is stored turned, as a
phone's portrait clip is, is read upright. A video's sound is not read.

Decoding uses FFmpeg 6, 7, 8 or 9 from the machine ([platforms](../platforms.md#ffmpeg-for-video)). At start the server prints
`video  on, FFmpeg 8 (...)`, or `video  off` with the reason, and then a video is refused with that reason. A video may be 1 GiB, in a container that holds the whole video (MP4/MOV,
Matroska/WebM, AVI, MPEG-PS/TS, Ogg, FLV, WMV, MXF, raw H.264/HEVC/AV1 and similar); playlists, manifests and scripts are refused.

Qwen3.8-Flash-Next's frames decode on the encoder's GPU with NVDEC (H.264, HEVC, AV1, VP9 and the older codecs FFmpeg's NVDEC takes); a stream NVDEC
refuses decodes on the CPU, with the same pixels. Qwen3.8-27B's frames always decode on the CPU. With `dynamic` the expert cache lends NVDEC the memory for the decode when no
reply is running; beside a running reply the video decodes on the CPU, and the reply keeps going
until the frames are encoded. Another question about the same video, in the same chat or a new one, starts from the video
already read.
