#!/usr/bin/env python3
"""Draws the pixel Salty of the console's chat: serve/web/salty-pixel.webp (every frame, lossless) and serve/web/buddy-art.js (where
each frame is and which ones an animation plays).

    git clone https://github.com/DumiFlex/pixel-mascots && git -C pixel-mascots checkout 66d52d56
    python3 tools/salty_frames.py pixel-mascots/mascots/cobble/art.js

The drawings are Cobble by DumiFlex (MIT, see THIRD_PARTY_LICENSES), unchanged: his own code paints every frame, also the ones that
lead into and out of an animation. Needs Node.js and Pillow.

A frame in buddy-art.js is four characters: width, height, and its place on the 100 x 80 grid he is drawn on. Its place in the sheet
follows from the order: rows of WIDTH pixels, the tall frames first. An animation is a list of frame numbers, two characters each.
"""
import hashlib
import json
import pathlib
import subprocess
import sys

from PIL import Image

ART = "1576ce8c4a47bce207b80d907f3d30db097b94e94ee4575f89f3d5e80d2047e6"     # art.js at the commit above
WEB = pathlib.Path(__file__).resolve().parents[1] / "serve" / "web"
WIDTH = 1000
FEET = (51, 78)                              # where his feet stand on the grid

# runs after art.js in the same context. [animation, a point to leave it every so many frames (0: only at its end), name, direction]
RENDER = r"""
const LOOPS = [['idle', 12], ['walk', 6, 'walkR', 1], ['walk', 6, 'walkL', -1], ['think', 12], ['ponder', 12], ['load', 12], ['charge', 12],
  ['read', 12], ['search', 12], ['scribe', 12], ['cast', 24], ['wave', 12], ['ask', 12], ['cold', 16], ['sleep', 0], ['peek', 0], ['drag', 0],
  ['fall', 0], ['sway', 12], ['dizzy', 12]];
const ONCE = [['hello', 12], ['hattoss', 12], ['yawn', 12], ['stretch', 12], ['hearts', 12], ['relight', 12], ['firefly', 12], ['bow', 12], ['land', 0]];
const plain = { shadow: false, outfit: 'plain', alone: 1 }, frames = [], seen = new Map(), clips = {};
const keep = d => { const s = d.map(c => c && c.length === 7 ? c.slice(1) : '').join(); if (!seen.has(s)) { seen.set(s, frames.length); frames.push(s); } return seen.get(s); };
const blend = (from, P, t) => { for (const k in REST) P[k] = lerp(from[k], P[k], ease(t)); return P; };
const leave = (id, f, o) => { const from = poseAt(id, f, o), rest = around(from, o); return [0, 1, 2, 3, 4].map(i => {
  const d = render(blend(from, poseAt('idle', i, { ...plain }), (i + 1) / 6), { ...plain, steady: true }), k = (5 - i) / 6;
  pieces(d, rest[0], k, true); pieces(d, rest[1], k); return keep(d); }); };
for (const [id, exit, name = id, dir] of LOOPS) {
  const o = { ...plain, dir, cycles: 1e6 }, steady = { ...o, steady: true }, base = A[id].item ? PULL : 0, c = { fps: fpsOf(id), exit, pre: [], body: [], outs: {}, start: base ? 0 : 6 };
  for (let f = 0; f < (base || 6); f++) { const P = poseAt(id, f, o); if (f < 5 && id !== 'fall') blend(poseAt('idle', 0, { ...plain }), P, (f + 1) / 6); c.pre.push(keep(render(P, o))); }
  for (let f = 0; f < A[id].len; f++) c.body.push(keep(render(poseAt(id, base + f, steady), steady)));
  if (exit) for (let f = 0; f < A[id].len; f += exit) c.outs[f] = leave(id, base + f, steady);
  clips[name] = c;
}
for (const [id, exit] of ONCE) {
  const c = { fps: fpsOf(id), exit, once: 1, pre: [], body: [], outs: {}, start: 0 };
  for (let f = 0; f < total(id); f++) c.body.push(keep(draw(id, f, { ...plain })));
  if (exit) for (let f = exit; f < total(id) - 4; f += exit) c.outs[f] = leave(id, f, { ...plain });
  clips[id] = c;
}
// standing with the eyes on something: two frames on the way there, the look, the same with the eyes shut
const look = (x, y, k, f) => keep(draw('idle', f, { ...plain, steady: true, gaze: { k, x, y } }));
for (const y of [-1, 0, 1]) for (const x of [-1, 0, 1]) if (x || y)
  clips[`look${x}${y}`] = { fps: 16, pre: [look(x, y, .35, 0), look(x, y, .7, 0)], body: [look(x, y, 1, 0)], blink: look(x, y, 1, 30) };
const shut = poseAt('idle', 0, { ...plain, steady: true }); shut.eye = 'shut';
clips.blink = { fps: 16, pre: [], body: [keep(render(shut, { ...plain, steady: true }))] };
console.log(JSON.stringify({ frames, clips, width: W, height: H }));
"""


def trim(clips: dict) -> None:
    """Takes out what buddy.js never plays: he strolls 18 frames at most, reels for 24 and falls for a second, and what he does in the
    hand, in the air and behind the field has no way in or out. A list keeps its length, with a frame that is kept."""
    def only(name, first=None, last=None, outs=None, pre=True):
        c = clips[name]
        if last is not None:
            c["body"] = [c["body"][min(max(i, first), last)] for i in range(len(c["body"]))]
        if outs is not None:
            c["outs"] = {f: v for f, v in c["outs"].items() if int(f) in outs}
        if not pre:
            c["pre"] = []
    only("walkL", 6, 18, (6, 12, 18))
    only("walkR", 6, 18, (6, 12, 18))
    only("dizzy", 6, 24, (12, 24))
    only("fall", 0, 23, pre=False)
    only("drag", pre=False)
    only("peek", pre=False)


def char(v: int) -> str:
    return chr(v + (35 if v < 57 else 36))      # printable, without the quote and the backslash


def paint(path: str, script: str) -> dict:
    """What `script` prints as JSON, run after the art.js at `path`, in its context."""
    source = pathlib.Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != ART:
        sys.exit(f"{path} is not the art.js of the pinned commit")
    run = subprocess.run(["node", "-"], input=source.decode() + "\n{" + script + "}\n", capture_output=True, text=True, encoding="utf-8", check=False)
    if run.returncode:
        sys.exit(run.stderr)
    return json.loads(run.stdout)


def picture(frame: str, grid: tuple) -> Image.Image:
    im = Image.new("RGBA", grid)
    im.putdata([(*bytes.fromhex(p), 255) if p else (0, 0, 0, 0) for p in frame.split(",")])
    return im


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    art = paint(sys.argv[1], RENDER)
    clips, grid = art["clips"], (art["width"], art["height"])
    trim(clips)
    parts = lambda c: [c["pre"], c["body"], *c.get("outs", {}).values(), [c["blink"]] if "blink" in c else []]
    cut = {}                                    # frame: its picture, cut to its pixels, and where that goes on the grid
    for i in sorted({i for c in clips.values() for part in parts(c) for i in part}):
        im = picture(art["frames"][i], grid)
        box = im.getbbox()
        cut[i] = im.crop(box), box[:2]
    order = sorted(cut, key=lambda i: (-cut[i][0].height, i))
    number = {i: n for n, i in enumerate(order)}
    x = y = row = 0
    place = []
    for i in order:
        w, h = cut[i][0].size
        if x + w > WIDTH:
            x, y, row = 0, y + row, 0
        place.append((x, y))
        x, row = x + w, max(row, h)
    sheet = Image.new("RGBA", (WIDTH, y + row))
    for i, at in zip(order, place):
        sheet.paste(cut[i][0], at)
    sheet.save(WEB / "salty-pixel.webp", lossless=True, quality=100, method=6)

    code = lambda frames: "".join(char(number[i] // 80) + char(number[i] % 80) for i in frames)
    out = {}
    for name, c in clips.items():
        d = out[name] = {"fps": c["fps"], "body": code(c["body"])}
        d.update({k: code(c[k]) for k in ("pre",) if c[k]})
        d.update({k: c[k] for k in ("start", "once", "exit") if c.get(k)})
        if c.get("outs"):
            d["outs"] = {int(f): code(v) for f, v in c["outs"].items()}
        if "blink" in c:
            d["blink"] = code([c["blink"]])
    js = lambda v: json.dumps(v, separators=(",", ":"))
    frames = "".join(char(v) for i in order for v in (*cut[i][0].size, *cut[i][1]))
    rows = ",\n".join(f"  {js(name)}: {js(d)}" for name, d in out.items())
    (WEB / "buddy-art.js").write_text(f'''"use strict";
/* Salty's animations for buddy.js, written by tools/salty_frames.py: do not edit. He is Cobble, drawn by DumiFlex
   (https://github.com/DumiFlex/pixel-mascots), MIT, see THIRD_PARTY_LICENSES. The pictures are in salty-pixel.webp. */
const BUDDY_ART = {{ width: {WIDTH}, height: {sheet.height}, frames: {js(frames)}, clips: {{
{rows} }} }};
if (typeof module !== "undefined") module.exports = {{ BUDDY_ART }};
''', encoding="utf-8", newline="\n")
    print(f"{len(order)} frames, {sheet.width} x {sheet.height}, {(WEB / 'salty-pixel.webp').stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
