"""Check one picture through the encoder alone, with no model loaded.

    python3 -m serve.checkimage photo.jpg --model models/Gemma-4-26B-A4B-it-NVFP4-F8.basalt

It reads the picture as a request would (converted and turned upright the same way), encodes it with the vision sidecar,
and prints the same line `--debug` prints. A slow or wrong encode can then be told apart from the model, and the check
runs on a machine where the pack does not fit the card.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from serve.engine.image_source import ImageSources, source_kind
from serve.engine.modelfile import ModelSpec, model_config
from serve.engine.vision import Vision, image_line

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "bin" / "basalt"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m serve.checkimage",
                                 description="encode one picture with the vision encoder and print its line")
    ap.add_argument("image", help="the picture to read")
    ap.add_argument("--model", required=True, metavar="PACK", help="the .basalt model file with the vision projector")
    ap.add_argument("--vision", default="cpu", metavar="MODE",
                    help="cpu, or the GPU number the sidecar runs on (default cpu); dynamic runs inside the engine and "
                         "is not available here")
    ap.add_argument("--engine", default=str(ENGINE), metavar="PATH",
                    help=f"the engine binary whose folder holds basalt-vision (default {ENGINE})")
    args = ap.parse_args(argv)

    image = Path(args.image).resolve()
    if not image.is_file():
        print(f"checkimage: {image} is not a file", file=sys.stderr)
        return 2
    if args.vision == "dynamic":
        print("checkimage: dynamic encodes inside the engine, so it needs the model loaded; use cpu or a GPU number",
              file=sys.stderr)
        return 2
    try:
        cfg = model_config(ModelSpec(path=str(Path(args.model).resolve()), vision=args.vision), args.engine)
    except (ValueError, OSError) as e:
        print(f"checkimage: {e}", file=sys.stderr)
        return 2
    vision = Vision(cfg["vision"], start=True)
    try:
        data = vision.read([str(image)], ImageSources(local=True))[0]
        timing = vision.read_report()
        vision.encode([data])
        infos = vision.report()
        info = infos[0] if infos else None
        for line in image_line(1, source_kind(str(image)), data, info, timing[0] if timing else None):
            print(line)
        return 0 if info is not None else 1
    except ValueError as e:
        print(f"checkimage: {e}", file=sys.stderr)
        return 1
    finally:
        vision.close()


if __name__ == "__main__":
    raise SystemExit(main())
