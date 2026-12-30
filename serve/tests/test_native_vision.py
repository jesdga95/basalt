"""Opt-in native AMD worker test. Run one backend at a time in a bounded service."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import zlib

from serve.models.qwen4 import Qwen4Template
from serve.native_amd import NativeEngine
from serve.native_tokenizer import load_tokenizer


def striped_png(left, right, width):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))

    header = struct.pack(">IIBBBBB", width, 256, 8, 2, 0, 0, 0)
    pixels = (b"\0" + left * (width // 2) + right * (width // 2)) * 256
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
            chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


@unittest.skipUnless(all(os.getenv("ANDESITE_NATIVE_" + k) for k in ("EXE", "SHARD", "PROJECTOR")),
                     "requires native worker, split model and vision projector")
class NativeVision(unittest.TestCase):
    @unittest.skipUnless(os.getenv("ANDESITE_NATIVE_JPEG"), "requires a baseline JPEG and VA-API")
    def test_hardware_jpeg(self):
        args = [os.environ["ANDESITE_NATIVE_EXE"], "--qwen4-vision"]
        if shaders := os.getenv("ANDESITE_NATIVE_SHADERS"):
            args.append(shaders)
        args.extend([os.environ["ANDESITE_NATIVE_PROJECTOR"], os.environ["ANDESITE_NATIVE_JPEG"]])
        check = subprocess.run(args, capture_output=True, text=True, timeout=120)
        print(check.stdout, flush=True)
        self.assertEqual(check.returncode, 0, check.stderr + check.stdout)
        self.assertIn("image decoder VAAPI ", check.stdout)
        self.assertIn("RGB max ", check.stdout)

    def test_image_replacement(self):
        shard = os.environ["ANDESITE_NATIVE_SHARD"]
        projector = os.environ["ANDESITE_NATIVE_PROJECTOR"]
        shaders = os.getenv("ANDESITE_NATIVE_SHADERS")
        tok = load_tokenizer(shard)
        command = [os.environ["ANDESITE_NATIVE_EXE"], "--qwen4-worker"]
        if shaders:
            command.append(shaders)
        worker = NativeEngine([*command, shard])
        self.addCleanup(worker.close)

        def request(line):
            worker._send(line)
            return worker._receive(120)

        def prompt(question):
            marker = "<|vision_start|><|image_pad|><|vision_end|>"
            text = Qwen4Template().render([dict(role="user", content=marker + question)],
                                          enable_thinking=False)
            ids = tok.encode(text, parse_special=True)
            self.assertEqual(ids.count(248056), 1)
            return ids

        solid = prompt("What color is the image? Answer in one word.")
        left = prompt("What color is the left half of this image? Answer in one word.")
        red, blue = bytes([255, 0, 0]), bytes([0, 0, 255])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.png"
            prefix = f"V\t{projector}\t{path}\t "
            self.assertTrue(request(prefix + "1").startswith("E "))
            # The split images have the same color histogram. Swap only the two halves.
            cases = [
                (left, "red", striped_png(red, blue, 320)),
                (left, "blue", striped_png(blue, red, 320)),
                (solid, "red", striped_png(red, red, 256)),
                (solid, "blue", striped_png(blue, blue, 256)),
            ]
            if jpeg := os.getenv("ANDESITE_NATIVE_JPEG"):
                # The hardware fixture has red on the left. Detect by content, not extension.
                cases.insert(0, (left, "red", Path(jpeg).read_bytes()))
            for ids, expected, pixels in cases:
                path.write_bytes(pixels)
                reply = request(prefix + " ".join(map(str, ids)))
                answer = []
                for step in range(6):
                    self.assertTrue(reply.startswith("T "), reply)
                    _, token, reused = reply.split()
                    self.assertEqual(reused, "0")
                    if int(token) in tok.eos_ids:
                        break
                    answer.append(int(token))
                    if step < 5:
                        reply = request("N " + token)
                result = tok.decode(answer).strip()
                print("left" if ids is left else "solid", expected, answer, repr(result), flush=True)
                # Score the answer line independently of any following explanation.
                with self.subTest(expected=expected, spatial=ids is left):
                    self.assertEqual(result.partition("\n")[0].strip().lower().rstrip("."), expected)
            # A text request identical to the expanded image IDs must never reuse the picture.
            pad = ids.index(248056)
            expanded = ids[:pad] + [248056] * 64 + ids[pad + 1:]
            expanded += answer[:5]
            self.assertTrue(request("P " + " ".join(map(str, expanded))).endswith(" 0"))
            over = ids + [1] * (2048 - len(ids))
            self.assertEqual(request(prefix + " ".join(map(str, over))), "E image exceeds context")
            self.assertEqual(request("R"), "OK")
            self.assertTrue(request("P 1").endswith(" 0"))
        worker.proc.stdin.close()
        self.assertEqual(worker.proc.wait(timeout=30), 0)
