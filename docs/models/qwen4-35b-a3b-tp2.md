# Qwen4-35B-A3B on two Turing cards (TP2, sm_75)

`bin/basalt-tp2` is a separate, opt-in executable that runs **Qwen4-35B-A3B** split tensor-parallel across two NVIDIA
Turing cards (`sm_75`, for example 2x RTX 2080 Ti 22 GB) over NVLink/PCIe P2P.  It is the Qwen4-35B-A3B geometry of
Strata's sFNX split engine, with the sm_75 kernels, the CUDA P2P rings and the MTP v2 drafter support ported into
Basalt.  Every layer is sharded over both cards (attention heads, GDN heads, routed and shared experts, and the output
vocabulary); the engine speaks sFNX's line protocol on stdin/stdout.

The Blackwell `bin/basalt` engine is unchanged: it still runs `.basalt` packs on `sm_120`/`sm_121` and is the engine the
server starts.

## Build

The executable is compiled for `sm_75` only and is not part of the default build:

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON
cmake --build --preset release --target basalt-tp2 basalt-vision-tp2
```

This produces `bin/basalt-tp2` and the image encoder sidecar `bin/basalt-vision-tp2` (the F16 `sm_75` build; the
Blackwell `bin/basalt-vision` is the same encoder in BF16).  The build needs the CUDA 13 toolkit (the same one Basalt
builds with); CUDA 13.2 compiles the `sm_75` kernels.  `BASALT_PYTHON_ENV=OFF` may be added when only the engine is
wanted.

## Prerequisites

- Two identical `sm_75` cards (the build refuses a card of another compute capability).
- `CUDA_VISIBLE_DEVICES` set to the two cards in the order to use (the engine uses devices 0 and 1).
- `iommu=pt` in the kernel command line when using the P2P rings, so both cards' IOMMU groups are `identity`; the engine
  checks this and refuses a translated group.  `lspci` / `nvidia-smi topo -m` should show the cards connected over
  NVLink (`NV2`).
- On PCIe cards, `Resizable BAR` at full card size (the rings store into the peer's BAR1; the engine checks it).
- A model converted for the split engine, from the Unsloth `Qwen4-35B-A3B` GGUF set:
  - trunk + PLE: `split-native-iq4nl-q8ple.gguf` (built by `tools/convert/qwen4_split_native.py`);
  - MTP: `mtp-bf16/rt-lr288-v2/` (built by `tools/convert/qwen4_mtp_lr288.py`);
  - for images: the release's `mmproj-F16.gguf` projector;
  - optionally an expert profile (`FNX_EXPERT_PROFILE=<file>`; the default is
    `src/models/qwen4exp/tp2/data/expert-routes.bin`), and `FNX_EXPERT_RAM_GIB=N` to keep N GiB of cold experts in
    host RAM.

The two conversion tools and their GGUF library are in `tools/convert/` (`qwen4_split_gguf.py`,
`qwen4_split_native.py`, `qwen4_mtp_lr288.py`, `mtp_qwen4_rt.py`, `basalt_gguf.py`, `basalt_quants.py`,
`basalt_quant_tables.py`).  They need `numpy` and read the published llama.cpp GGUF directly:

```sh
# trunk (40 layers, merged tensors split) + Q8_0 PLE table in one split-native GGUF
python3 tools/convert/qwen4_split_native.py \
    --gguf Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    --ple-gguf Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf \
    --out split-native-iq4nl-q8ple.gguf
# the official MTP block as the engine's runtime directory (dense.bin + experts-q4_0.bin)
python3 tools/convert/qwen4_mtp_lr288.py \
    --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp-bf16/rt-lr288-v2
```

The engine's `--mtp` uses `draft_vocab.bin` inside the runtime directory; pass `--draft-vocab FILE` (whole `int32`
token ids) or copy one into the directory if it has none.

## Run

```sh
CUDA_VISIBLE_DEVICES=0,1 \
bin/basalt-tp2 --serve \
  --native /path/to/split-native-iq4nl-q8ple.gguf \
  --mtp /path/to/mtp-bf16/rt-lr288-v2 \
  --max-context 1048576 --spec 2 --lookup 15 \
  --conversation-cache-mib 4096 --batch 1
```

The process prints `INFO ...` and then `READY <ctx> stop`, and accepts the sFNX protocol on stdin:
`GEN <max_new> [key=value ...] <ids>`, `BGEN <slot> ...`, `STOP`, `BSTOP <slot>`, `BYIELD <slot>`, `QUIT`.
On start it prints `NVLink/CUDA P2P enabled between 2 cards ...` when the P2P rings are active.

Useful environment variables (the same names as the split engine): `FNX_EXPERT_RAM_GIB` (GiB of routed experts kept in
RAM; `off` keeps every expert on the cards), `FNX_EXPERT_PROFILE` (expert route tallies in the
`data/expert-routes.bin` format), `FNX_ARENA`, `FNX_RING_F32`, `FNX_ONEHOP`, `FNX_PF_JOB`.

### Basalt server

The TP2 engine also runs behind Basalt's own Python server.  The server tokenizes, renders the chat template and
speaks the OpenAI/Anthropic APIs; the engine supplies token ids.  The server reads the tokenizer and model name from a
metadata/tokenizer `.basalt` pack, plus the vision projector when images are enabled (the TP2 engine loads its
native files itself), and `tools/tp2_engine.py`
adapts the server's engine arguments to `bin/basalt-tp2`:

```sh
python3 tools/tp2_meta_pack.py --tokenizer /path/to/tokenizer \
    --name qwen4-35b-a3b-iq4nl-tp2-nvlink --out /path/to/tp2-meta.basalt \
    --mmproj /path/to/mmproj-F16.gguf

cat > /path/to/tp2.json <<'EOF'
{
  "version": 2,
  "engine": {
    "native": "/path/to/split-native-iq4nl-q8ple.gguf",
    "mtp": "/path/to/mtp-bf16/rt-lr288-v2",
    "max-context": 1048576,
    "spec": 3,
    "lookup": 15,
    "conversation-cache-mib": 4096
  },
  "models": [
    {
      "model": "/path/to/tp2-meta.basalt",
      "alias": "qwen4-35b-a3b-iq4nl-tp2-nvlink",
      "gpu": [0, 1],
      "gpu-mode": "tensor",
      "vision": "2",
      "vision-exe": "/path/to/bin/basalt-vision-tp2"
    }
  ]
}
EOF

python3 -m serve.server --engine-bin tools/tp2_engine.py --config /path/to/tp2.json \
    --host 127.0.0.1 --port 8095
```

`tools/tp2_meta_pack.py` prints the engine log path the server chooses.  The `FNX_*` variables above are inherited
from the server's environment.  The engine accepts `--grammar on` and enforces request grammars (JSON schema,
JSON object, tools, raw GBNF) in solo and, with `--max-running`, in batch slots; the server's grammar enforcement stays on.
A grammar lane takes one row a window without drafts, while the other lanes keep theirs.  Images use Basalt's
`bin/basalt-vision-tp2` sidecar (`"vision": "cpu"` or a GPU number such as `"2"`); the pack stores
the projector and `tools/tp2_meta_pack.py` rewrites its F16 matrices to the BF16/F32 the encoder reads, which the
F16 `sm_75` kernel converts on the way to the device.  DFlash2 is not built; the MTP drafter and n-gram lookup are.

## Limits

- `basalt-tp2` is a two-card TP2 engine for the Qwen4-35B-A3B (`q4lite`) shape only; it is not a mode of `bin/basalt`
  for other models.  Other Basalt models and `.basalt` packs still require a Blackwell card.
- DFlash2 is not built into this port; the MTP drafter (`--mtp DIR`) and n-gram prompt lookup (`--lookup N`) are.
- Images use Basalt's `bin/basalt-vision-tp2` sidecar and the release's mmproj.  The engine's `--vision` flag enables
  the GENI request line that receives the sidecar's SVE1 embeddings.
- The image sidecar runs on the CPU or on an `sm_75` GPU (`"vision": "cpu"` or a GPU number); the GPU path uses the
  F16 Turing tensor-core kernels.
- The GPU tests and the quality suite run on Blackwell; this executable's kernels are the Strata split engine's sm_75
  set, already checked against that engine's references (see its `FNX_PF_GDN_CHECK` and kernel self-tests).
