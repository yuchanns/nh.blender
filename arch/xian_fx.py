"""Render from the workspace root with Blender's Python.

taskpolicy -a /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 --python shots/nh-blender/xian_fx.py

xian_mat_1x.png stores unfiltered R8 IDs on the native 800x450 plate:
0 static / local light receiver, 1 pool, 2 spout, 3 fire, 4 cloud sea.
Lighting and reflection use world-space positions from the same camera sample.
"""

import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import render_fx as fx
import render_pixel as rp
from xian_pixel import CLOUD, bake, ink


class Spring(fx.Water):
    def __init__(self, p, mat, outline):
        super().__init__(p, mat, outline)
        # Only the sunlit paper behind the pine reflects into the water.
        self.window = p.is_mat("pane") & ~outline
        self.window_x = round(np.median(p.cols[self.window]))


class Animation:
    def __init__(self, b):
        self.b = b
        p, mat = b.plate, b.mat
        self.fire = fx.Flames(p, mat, b.lines)
        self.fire.ink |= ~p.live
        self.water = Spring(p, mat, b.lines[0])
        self.cloud = mat == CLOUD
        self.bronze = p.is_kind("furnace") & p.is_mat("bronze jade")
        self.wet = (mat == fx.POOL) | (mat == fx.FALL)
        self.near = fx.distance_squared(p, mat == fx.FIRE) <= 64**2
        self.receiver = p.live & self.near & ~b.lines[0] & ~b.lines[1]
        print("Visible flame pixels per lamp", self.fire.seeds, flush=True)
        if set(np.flatnonzero(self.fire.seeds)) != set(b.lamps):
            raise ValueError("A lamp lost its visible wick")

    def frame(self, index):
        b = self.b
        t = index / fx.N
        power = fx.flicker(t)
        rgb = b.lit.astype(np.float32)
        for lamp, (at, response) in b.lamps.items():
            rgb[at] += response * (power[lamp] - 1)

        emission = np.zeros_like(rgb)
        tongues = self.fire.draw(rgb, emission, t, power)
        self.water.draw(rgb, emission, t)
        water = np.zeros_like(rgb)
        water[self.wet] = emission[self.wet]
        emission[self.wet] = 0
        bloom = sum(rp.d.blur(emission, r) * gain for r, gain in [(2, 0.43), (6, 0.46), (15, 0.52)])
        bloom[tongues] *= 0.24
        bloom[self.bronze] *= 0.38
        bloom[self.wet] = rp.d.blur(water, 1)[self.wet] * 0.63
        rgb += bloom * np.maximum(0.18, 1 - rgb / 315)
        # Keep all directional shading and sky pixels outside the light volumes immutable.
        keep = ~(self.receiver | self.wet)
        rgb[keep] = b.lit[keep]
        sky, _ = b.sky.frame(t)
        rgb[self.cloud] = sky[self.cloud]
        return ink(rp.byte(rgb), b.lines)


def closeups(frame):
    return fx.upscale(np.hstack((frame[31:256, 168:368], frame[149:374, 468:668])), 4)


def save_stills(b, first):
    for name, pixels in [
        ("lit", fx.upscale(first, 2)),
        ("base", fx.upscale(b.base, 2)),
        ("mat_1x", b.mat[..., None]),
        ("compare", np.hstack((fx.load_v2("lit"), first))),
    ]:
        rp.d.png(rp.OUT / f"xian_{name}.png", pixels)


def main():
    b = bake()
    anim = Animation(b)
    outline = b.lines[0]
    static = (b.mat == 0) & ~anim.receiver
    changed = np.zeros_like(static)
    steps = []
    diffs = []
    previous = None
    with fx.encoder("xian_fx_loop.mp4") as movie, fx.encoder("xian_fx_zoom.mp4") as zoom:
        for i in range(fx.N + 1):
            frame = anim.frame(i)
            if not np.array_equal(frame[outline], b.base[outline]):
                raise ValueError(f"Silhouette shift at {i}")
            if i == 0:
                first = frame
                save_stills(b, first)
            else:
                delta = np.abs(frame.astype(np.int16) - previous)
                steps.append(np.bincount(b.mat[delta.any(axis=2)], minlength=5))
                diffs.append([delta[b.mat == tag].mean() for tag in range(5)])
                changed |= (frame != first).any(axis=2)
            if i == fx.N:
                if not np.array_equal(first, frame):
                    raise ValueError("Loop endpoint differs from the first frame")
                break
            movie.stdin.write(fx.upscale(frame, 2).tobytes())
            zoom.stdin.write(closeups(frame).tobytes())
            previous = frame
    if movie.returncode or zoom.returncode:
        raise RuntimeError("ffmpeg failed")
    print("Changed by tag", np.bincount(b.mat[changed], minlength=5))
    print("Minimum changed per step", np.min(steps, axis=0))
    print("Static pixels", static.sum(), "changed", (static & changed).sum())
    print("Distant static pixels", ((b.mat == 0) & ~anim.near).sum())
    print("Sun and flame reflections", np.min(anim.water.hits, axis=0))
    print("Mean step delta by ID", np.round(np.mean(diffs, axis=0), 4))
    print("Wrap delta by ID", np.round(diffs[-1], 4))
    if (
        (changed & static).any()
        or not np.min(steps, axis=0).all()
        or not np.min(anim.water.hits, axis=0).all()
    ):
        raise ValueError("Check motion isolation and reflection hits")
    print("Seam, static pixels, material motion and silhouettes verified", flush=True)


if __name__ == "__main__":
    main()
