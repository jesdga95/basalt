#!/usr/bin/env python3
"""Draws the pictures of the share cards' second look: serve/web/salty-cards.webp, lossless, for share.js.

    python3 tools/salty_cards.py pixel-mascots/mascots/cobble/art.js          (the checkout tools/salty_frames.py names)

One picture pixel is 8 pixels of the 1200 x 630 card. The file has a row of CELL x CELL frames for each pose of POSES, FRAMES of them,
his feet at FOOT; under them the grounds, each the whole card's 150 x 79, side by side in the same order.
Salty is Cobble by DumiFlex (MIT, see THIRD_PARTY_LICENSES), unchanged; the grounds are drawn here. Needs Node.js and Pillow.
"""
import math
import pathlib
import random
import sys

from PIL import Image

import salty_frames

CELL, FRAMES, FOOT = 64, 48, (33, 62)       # the cell; his feet in it
W, H = 150, 79                              # the card
ART_LEFT = 88                               # the figures end before it: nothing but the glow is drawn left of it
SALTY = (119, 63)                           # his feet on the card
# pose: his animation and its first frame (a pose with a thing in his hands takes it out before the loop starts)
POSES = {"wave": ("wave", 0), "hex": ("cast", 0), "focus": ("deep", 0), "rune": ("read", 14), "orbs": ("juggle", 0), "overcharge": ("turbo", 0)}

STONE, GOLD, PALE, LAVA, RED = "#12161A", "#FFB547", "#FFF1D6", "#FF6B1C", "#C23A10"
GLOW = ((17, "#AD4519"), (28, "#913614"), (39, "#702910"), (50, "#4E1E0F"), (60, "#371910"), (71, "#231714"), (82, "#181615"))   # how far each step of it goes
# Overcharge: he glows himself, so his ground is cold basalt and the light comes from the lightning
COLD = ((17, "#262C35"), (28, "#21272F"), (39, "#1D2229"), (50, "#191E24"), (62, "#161A20"))
BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]


def rgb(c):
    return tuple(bytes.fromhex(c[1:]))


def mix(a, b, t):
    return tuple(round(p + (q - p) * t) for p, q in zip(rgb(a) if isinstance(a, str) else a, rgb(b) if isinstance(b, str) else b))


class Ground:
    def __init__(self, pose):
        self.im, self.rnd = Image.new("RGB", (W, H), rgb(STONE)), random.Random(pose)
        self.glow(*((COLD, "#8FA3B8", .10) if pose == "overcharge" else (GLOW, GOLD, .19)))
        getattr(self, pose)()
        self.platform()

    def put(self, x, y, c, t=1.0):
        x, y = round(x), round(y)
        if ART_LEFT <= x < W and 0 <= y < H:
            self.im.putpixel((x, y), mix(self.im.getpixel((x, y)), c, t))

    def line(self, a, b, c, t=1.0):
        n = max(1, round(max(abs(a[0] - b[0]), abs(a[1] - b[1]))))
        for i in range(n + 1):
            self.put(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, c, t)

    def shape(self, points, c, t=1.0):
        for a, b in zip(points, points[1:] + points[:1]):
            self.line(a, b, c, t)

    def star(self, x, y, r, c=GOLD):
        self.put(x, y, PALE)
        for d in range(1, r + 1):
            for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
                self.put(x + dx, y + dy, c, 1 - .28 * (d - 1))

    def hexagon(self, x, y, s, c, t=1.0):
        """A pointy one, 4s + 1 wide and high, whose edges are clean steps."""
        self.shape([(x, y - 2 * s), (x + 2 * s, y - s), (x + 2 * s, y + s), (x, y + 2 * s), (x - 2 * s, y + s), (x - 2 * s, y - s)], c, t)

    def glow(self, steps, ray, much):
        """A glow behind him in steps with broken edges, and rays from the same place; it is gone where the figures are."""
        cx, cy = SALTY[0] - 1, SALTY[1] - 23
        for y in range(H):
            for x in range(W):
                far = math.hypot((x - cx) * (1.3 if x < cx else 1), y - cy)
                edge = far + (BAYER[y % 4][x % 4] - 7.5) / 16 * 7
                c = next((rgb(c) for r, c in steps if edge < r), rgb(STONE))
                if math.floor((math.degrees(math.atan2(y - cy, x - cx)) + 367) / 15) % 2:
                    c = mix(c, ray, max(0, much * (1 - far / 80)))
                self.im.putpixel((x, y), c)

    def platform(self):
        """A slab of basalt under his feet, a hexagon seen from a little above, with lava in its joints."""
        cx, cy = SALTY[0] - 1, SALTY[1]
        half = lambda dy: 26 - round(13 * abs(dy) / 4)
        for dx in range(-26, 27):                    # its front, then the top over it
            low = min(4, (26 - abs(dx)) * 4 // 13)
            for dy, c in ((1, "#2C2B35"), (2, "#2C2B35"), (3, "#17131C")):
                self.put(cx + dx, cy + low + dy, c)
        for dy in range(-4, 5):
            for dx in range(-half(dy), half(dy) + 1):
                rim = abs(dy) == 4 or abs(dx) > half(dy) - 3
                self.put(cx + dx, cy + dy, "#41414C" if not rim else "#777986" if dy < 0 else "#5A5B67")
        for a, b in (((-20, 0), (-11, -2)), ((-11, -2), (-4, -3)), ((8, 3), (15, 2)), ((15, 2), (21, 0)), ((-13, 2), (-6, 2))):
            self.line((cx + a[0], cy + a[1]), (cx + b[0], cy + b[1]), LAVA)
        for dx in (-13, 13):
            self.line((cx + dx, cy + 5), (cx + dx, cy + 6), RED)

    def sparks(self, n):
        for _ in range(n):
            x, y = self.rnd.randrange(90, W - 3), self.rnd.randrange(4, 60)
            if abs(x - SALTY[0]) < 26 and y > 18:
                continue
            self.put(x, y, GOLD, .8)

    def wave(self):
        for x, y, r in ((97, 13, 3), (141, 22, 3), (108, 6, 2), (133, 8, 2), (91, 34, 2), (145, 43, 2)):
            self.star(x, y, r)
        self.sparks(26)

    def hex(self):
        for x, y, s, t in ((98, 11, 4, 1), (140, 18, 3, 1), (117, 6, 2, .9), (145, 37, 2, .8), (130, 7, 1, .8), (108, 21, 1, .7), (91, 45, 1, .8)):
            self.hexagon(x, y, s, GOLD, t)
            if s > 2:
                self.hexagon(x, y, s - 2, LAVA)
        self.sparks(14)

    def focus(self):
        cx, cy = SALTY[0] - 1, SALTY[1] - 24
        for r, gap, t in ((30, 1, .75), (36, 5, .75), (42, 7, .5)):
            for a in range(0, 720):
                if a * r * math.pi / 360 % gap < 1:
                    self.put(cx + r * math.cos(a * math.pi / 360), cy + r * math.sin(a * math.pi / 360), GOLD, t)
        self.sparks(8)

    def rune(self):
        signs = ("101111010010010", "010101010101101", "100110101110100", "010110011010010", "010111101010010", "110011110100100", "111101101101101")
        for i, (x, y, t) in enumerate(((94, 10, 1), (107, 4, 1), (138, 12, 1), (126, 4, .9), (89, 25, 1), (145, 27, 1), (101, 21, .7), (88, 42, .9), (146, 43, .8))):
            for j, on in enumerate(signs[i % len(signs)]):
                if on == "1":
                    self.put(x + j % 3, y + j // 3, GOLD, t)
        self.sparks(12)

    def orbs(self):
        for x, y, c in ((94, 12, GOLD), (143, 15, "#5FD3C4"), (90, 33, LAVA), (146, 36, GOLD), (136, 5, PALE)):
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if abs(dx) + abs(dy) < 4:
                        self.put(x + dx, y + dy, c, .8 if (dx, dy) == (-1, -1) else .4)
        self.sparks(14)

    def overcharge(self):
        def bolt(*points):
            way = [(a[0] + (b[0] - a[0]) * i / 12, a[1] + (b[1] - a[1]) * i / 12) for a, b in zip(points, points[1:]) for i in range(12)]
            for y in range(H):                       # what it lights up around it
                for x in range(ART_LEFT, W):
                    near = min(math.hypot(x - p, y - q) for p, q in way) + (BAYER[y % 4][x % 4] - 7.5) / 16 * 3
                    if near < 7:
                        self.put(x, y, "#C24D1F" if near < 3.5 else "#8F3516", .6 if near < 3.5 else .4)
            for dx, c in ((-1, GOLD), (1, GOLD), (0, PALE)):
                for a, b in zip(points, points[1:]):
                    self.line((a[0] + dx, a[1]), (b[0] + dx, b[1]), c)
        tip = (SALTY[0] - 24, SALTY[1] - 38)
        bolt((101, 0), (97, 7), (102, 10), (96, 17), tip)
        bolt((139, 0), (143, 9), (137, 14), (145, 25), (141, 30), (146, 40))
        bolt((121, 0), (118, 5), (122, 8), (119, 13))
        for a, b in (((145, 25), (149, 22)), ((137, 14), (131, 18)), ((102, 10), (108, 14))):
            self.line(a, b, GOLD)
        self.sparks(16)


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    art = salty_frames.paint(sys.argv[1], f"""
      const out = [];
      for (const [id, from] of {[list(v) for v in POSES.values()]}) for (let f = 0; f < {FRAMES}; f++)
        out.push(render(poseAt(id, from + f, {{ shadow: false, outfit: 'plain', alone: 1, cycles: 1e6, steady: true }}), {{ shadow: false, outfit: 'plain', alone: 1, cycles: 1e6, steady: true }}).map(c => c && c.length === 7 ? c.slice(1) : '').join());
      console.log(JSON.stringify({{ frames: out, width: W, height: H }}));""")
    sheet = Image.new("RGBA", (CELL * FRAMES, CELL * len(POSES) + H))
    for i, frame in enumerate(art["frames"]):
        im = salty_frames.picture(frame, (art["width"], art["height"]))
        x, y = salty_frames.FEET[0] - FOOT[0], salty_frames.FEET[1] - FOOT[1]
        sheet.paste(im.crop((x, y, x + CELL, y + CELL)), (i % FRAMES * CELL, i // FRAMES * CELL))
    for i, pose in enumerate(POSES):
        sheet.paste(Ground(pose).im, (i * W, CELL * len(POSES)))
    out = salty_frames.WEB / "salty-cards.webp"
    sheet.save(out, lossless=True, quality=100, method=6)
    print(f"{len(art['frames'])} frames, {sheet.width} x {sheet.height}, {out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
