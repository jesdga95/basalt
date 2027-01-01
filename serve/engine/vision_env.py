"""GPU and vision environment helpers shared by the engine and vision encoder processes."""
from __future__ import annotations

import os
import subprocess


def gpu_text(value) -> str:
    """A gpu setting as the engine reads it: "" (unset) or the text; a config may give a number or a list of them."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ",".join(str(x).strip() for x in value)
    return str(value).strip()


GPU_MODES = ("peer", "split", "tensor", "pool")


def check_gpu(value, mode=None, share=None) -> None:
    """ValueError with the engine's text unless gpu, gpu-mode and gpu-share read as settings. What needs the cards (`all`)
    or the model is left to the engine's --gpu-plan."""
    text, mode_text, share_text = gpu_text(value), gpu_text(mode), gpu_text(share)
    cards = None                                    # how many cards gpu names; None: not known without the engine
    if text == "":
        cards = 1
    elif text != "all":
        items = [x.strip() for x in text.split(",")]
        if not all(x.isdigit() for x in items) or len(set(int(x) for x in items)) != len(items):
            raise ValueError(f'gpu "{text}": expected a card number like 0, a list like 0,1 (the first is the main card), '
                             "or all; see docs/configuration/gpus.md")
        cards = len(items)
    if mode_text and mode_text not in GPU_MODES:
        raise ValueError(f'gpu-mode "{mode_text}": expected peer, split, tensor or pool; see docs/configuration/gpus.md')
    shown = text or "0"
    if cards is not None and cards > 1 and not mode_text:
        raise ValueError(f"gpu {text} names {cards} cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md")
    if cards == 1 and mode_text:
        raise ValueError(f'gpu-mode {mode_text}: gpu names one card (gpu "{shown}"); a mode needs two or more')
    if cards == 1 and share_text:
        raise ValueError(f'gpu-share: gpu names one card (gpu "{shown}"); shares need two or more')
    if mode_text == "pool" and share_text:
        raise ValueError("gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica")
    if share_text:
        items = [x.strip() for x in share_text.split(",")]
        try:
            numbers = [float(x) for x in items]
        except ValueError:
            numbers = []
        if not numbers or not all(n > 0 and n != float("inf") for n in numbers) or (cards is not None and len(numbers) != cards):
            n = f" ({cards} cards)" if cards is not None else ""
            raise ValueError(f'gpu-share "{share_text}": expected one positive number per card of gpu{n}, like 3,1')


def gpu_list(cfg: dict) -> list:
    """The cards the engine runs on, main first, as CUDA_VISIBLE_DEVICES names them (nvidia-smi numbers, or a UUID
    where the environment gave one); [] when none was chosen (the mock engine)."""
    g = gpu_text(cfg.get("gpu"))
    if g in ("", "all"):
        return []
    return [int(x) if x.isdigit() else x for x in (w.strip() for w in g.split(",")) if x]


def gpus_in_play(cfg: dict, args: list[str] | None = None) -> list[int]:
    """The nvidia-smi numbers of the GPUs the engine uses, its main card first, then any offload cards; [0] if none."""
    cards = [i for i in cfg.get("gpu_smi") or [] if isinstance(i, int) and i >= 0] or [i for i in gpu_list(cfg) if isinstance(i, int)] or [0]
    words = list(args if args is not None else cfg.get("args") or [])
    for flag in ("--vision-gpu", "--drafter-gpu"):
        card = offload_gpu_card({"args": words}, flag)
        if card is not None and card not in cards: cards.append(card)
    return cards


def engine_args(cfg: dict) -> list[str]:
    """The engine arguments the model file carries."""
    return list(cfg["args"])


def offload_gpu_card(cfg: dict, flag: str) -> int | None:
    """The nvidia-smi card named by an engine offload flag; None when unset or negative."""
    from serve.engine.flags import flag_int
    value = flag_int(list(cfg.get("args") or []), flag)
    return value if value is not None and value >= 0 else None


def child_env(cfg: dict) -> dict:
    """The engine environment: the --gpu cards, plus every offload card named in the args."""
    env = dict(os.environ)
    cards = gpu_list(cfg)
    if cards:                                      # number cards as nvidia-smi does
        for flag in ("--vision-gpu", "--drafter-gpu"):
            extra = offload_gpu_card(cfg, flag)
            if extra is not None and extra not in cards:
                cards = [*cards, extra]
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # CUDA's default order differs
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in cards)
    if cfg.get("ram_table_share"):
        env["BASALT_RAM_TABLE_SHARE"] = str(cfg["ram_table_share"])
    return env


VISION_MODES = ("off", "dynamic", "cpu")
VISION_USAGE = "vision: use one of " + ", ".join(VISION_MODES) + " or a GPU number, as nvidia-smi numbers them"


def vision_mode(value) -> str:
    """The --vision setting: one of VISION_MODES (None: "off") or a GPU number as a string (the sidecar's own
    card); booleans and anything else are a ValueError."""
    if value is None:
        return "off"
    text = str(value).strip().lower()
    if text in VISION_MODES:
        return text
    if text.isascii() and text.isdigit():                 # odd Unicode digits are the error, not int()'s guess
        return str(int(text))
    raise ValueError(f"{VISION_USAGE} (got {value!r})")


def vision_card(mode) -> int | None:
    """The GPU number a vision mode names (the sidecar's own card); None for off, dynamic and cpu."""
    text = str(mode).strip()
    return int(text) if text.isascii() and text.isdigit() else None


def vision_env(env: dict, mode) -> dict:
    """The encoder process's environment: a GPU-numbered vision mode runs the sidecar on that card alone; the
    other modes inherit the engine's environment."""
    card = vision_card(mode)
    if card is None:
        return env
    env = dict(env)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(card)
    return env


def gpu_card_name(index: int) -> str | None:
    """A card's name from one nvidia-smi query; None if unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
        name = out.stdout.strip().splitlines()[0].strip() if out.returncode == 0 and out.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        return None
    return name.removeprefix("NVIDIA GeForce ").removeprefix("NVIDIA ") or None


def vision_item(vision: dict | None, cfg: dict) -> str | None:
    """The startup item for image input: where the encoder runs; None when it is off."""
    if not vision:
        return None
    gpu = vision_card(vision.get("mode") or "cpu")
    if gpu is not None:
        return f"vision=gpu{gpu}"
    if vision.get("mode") == "dynamic":
        listed = gpu_list(cfg)
        return f"vision=gpu{listed[0] if listed else 0}"
    return "vision=cpu"
