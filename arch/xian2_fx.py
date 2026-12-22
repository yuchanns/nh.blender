"""Run from the workspace root. Append -- --preview for a temporary native still.

R8 material IDs are 0 static or local light receiver, 1 stream and spring,
2 waterfall and spray, 3 fire including the paper diffusers.
"""

import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import render_fx as fx
import render_pixel as rp
from xian2_pixel import bake, ink, shift


def preview(frame):
    path = Path("/private/tmp/xian2_review")
    path.mkdir(parents=True, exist_ok=True)
    rp.d.png(path / "xian2_preview.png", frame)


class Current(fx.Water):
    """Cache reflection intersections once. The banks can reach every frame edge."""

    def __init__(self, p, mat):
        self.pool = np.where(mat == fx.POOL)
        self.fall = np.where(mat == fx.FALL)
        self.fall_z = p.pos[self.fall][:, 2].astype(float)
        y, x = self.pool
        h = p.pos[:, :, 2] * p.pitch * p.rotation[2, 1]
        self.samples = []
        wet = p.is_mat("water")
        for dx in range(-2, 3):
            steps = np.arange(1, 112)
            rows = np.maximum(0, y[:, None] - steps)
            cols = np.clip(x + dx, 0, rp.W - 1)
            diff = h[rows, cols[:, None]] - h[self.pool][:, None] - steps * 0.5
            valid = (diff >= -0.25) & (diff < 5.0) & ~wet[rows, cols[:, None]] & (rows > 0)
            self.samples.append(
                np.stack((y - steps[valid.argmax(axis=1)], cols, valid.any(axis=1)), axis=1)
            )
        self.samples = np.asarray(self.samples)
        self.edge = np.zeros_like(y, bool)
        for offset in rp.CARDINAL:
            self.edge |= ~shift(wet, offset)[self.pool]
        self.foam = p.is_mat("foam")[self.fall]
        self.spring = p.pos[self.pool][:, 2] > 0
        self.fall_x = p.pos[self.fall][:, 0]
        print("Water pixels, spring and stream", self.spring.sum(), (~self.spring).sum(), flush=True)

    def reflect(self, rgb, dx):
        rows, cols, hit = self.samples[dx + 2, np.arange(len(dx))].T
        reflected = rgb[rows, cols] * [0.359, 0.728, 0.82]
        reflected[hit == 0] = [53, 177, 182]
        return reflected, np.zeros_like(dx, bool)

    def draw(self, rgb, emission, t):
        # Reuse v2's integer normal displacement, highlights and vertical flow.
        pool = rgb[self.pool].copy()
        super().draw(rgb, emission, t)
        y, x = self.pool
        a = fx.noise(y * 0.413 - 4 * t, x * 0.108 + np.sin(y * 0.133), 4)
        b = fx.noise(y * 0.126 - 2 * t, x * 0.051, 2)
        water = 0.524 * rgb[self.pool] + 0.476 * pool
        water *= [0.825, 1.052, 0.946]
        water += ((b > 0.651) * 1.0 - (b < 0.314) * 0.87)[:, None] * [11, 21, 9]
        water[(a > 0.817) | (self.edge & (a > 0.397))] += [67, 65, 54]
        water[(a > 0.92) | (self.edge & (b > 0.715))] = [211, 254, 239]
        ring = np.hypot(x - 566, 2 * (y - 287))
        crest = self.spring & ((ring / 13 - 4 * t) % 1 < 0.132)
        water[crest] += [77, 65, 54]
        rgb[self.pool] = water
        emission[self.pool] = np.maximum(water - [104, 195, 198], 0)
        # Follow the curving lip in world space, so the far edge does not
        # slide sideways as the vertical streaks travel down the rock.
        stream = fx.noise(-self.fall_z * 2.961 - 7 * t, self.fall_x * 19.3, 7)
        mask = self.foam | (self.fall_z < 0.427)
        fall = rgb[self.fall] * [0.813, 0.958, 0.969] + [2, 20, 14]
        fall[stream > 0.661] += [48, 23, 11]
        fall[mask & (stream > 0.32)] = [216, 255, 248]
        fall[mask & (stream > 0.635)] = [251, 255, 253]
        rgb[self.fall] = fall
        emission[self.fall] = np.maximum(fall - [143, 199, 205], 0)


class Animation:
    def __init__(self, b):
        self.b = b
        p, mat = b.plate, b.mat
        paper = p.is_kind("lightbox") & (mat == fx.FIRE)
        self.paper = []
        self.water = Current(p, mat)
        self.wet = (mat == fx.POOL) | (mat == fx.FALL)
        self.fire = fx.Flames(p, np.where(paper, 0, mat), b.lines)
        self.fire.ink |= ~self.fire.mask
        self.receiver = np.zeros_like(p.live)
        owners = list(b.lights)
        if set(np.unique(p.owner[mat == fx.FIRE])) != set(owners):
            raise ValueError("A stove flame, lantern or candle is hidden")
        if owners != sorted(owners) or len(owners) > len(fx.flicker(0)):
            raise ValueError("Lamp order or phase count changed")
        self.fire.lamp = np.searchsorted(owners, p.owner[self.fire.mask])
        for i, owner in enumerate(owners):
            loc, _ = b.lights[owner]
            self.receiver[loc] = True
            y, x = np.where((p.owner == owner) & (mat == fx.FIRE))
            print("Emitter", owner, "source and receiver pixels", len(x), len(loc[0]), flush=True)
            center = (p.rows - y.mean()) ** 2 + (p.cols - x.mean()) ** 2
            self.receiver |= center < 24**2
            if paper[y[0], x[0]]:
                u = (x - x.mean()) / (np.ptp(x) * 0.54)
                v = (y - y.mean()) / (np.ptp(y) * 0.56)
                self.paper.append((i, (y, x), u, v, (y - y.min()) % 4 == 0))
        self.receiver &= (mat == 0) & ~b.lines[0] & ~b.lines[1] & ~p.plant
        self.static = (mat == 0) & ~self.receiver

    def frame(self, index):
        b = self.b
        t = index / fx.N
        power = fx.flicker(t)
        rgb = b.lit.astype(np.float32)
        for i, (loc, flux) in enumerate(b.lights.values()):
            rgb[loc] += flux * (power[i] - 1)
        emission = np.zeros_like(rgb)
        tongues = self.fire.draw(rgb, emission, t, power)
        for i, loc, u, v, ribs in self.paper:
            core = u**2 + 0.58 * (v - 0.111 * np.sin(fx.TAU * 3 * t + i)) ** 2
            band = np.digitize(core - 0.496 * (power[i] - 1), [0.213, 0.562])
            c = np.array([[255, 183, 66], [255, 101, 36], [221, 48, 32]])[band] * (
                0.525 + 0.475 * power[i]
            )
            c[ribs] *= [0.974, 0.79, 0.81]
            rgb[loc] = c
            emission[loc] = c * [0.938, 0.734, 0.3]
        bloom = rp.d.blur(emission, 2) * 0.459 + rp.d.blur(emission, 6) * 0.69
        bloom[tongues] *= 0.23
        self.water.draw(rgb, emission, t)
        bloom[self.wet] = rp.d.blur(emission, 1)[self.wet] * 0.43
        rgb += bloom * np.maximum(0.112, 1 - rgb / 309)
        rgb[self.static] = b.lit[self.static]
        return ink(rp.byte(rgb), b.lines)


def closeups(frame):
    return fx.upscale(np.hstack([frame[34:259, 158:358], frame[153:378, 462:662]]), 4)


def stills(b, frame):
    for name, image in [
        ("lit", fx.upscale(frame, 2)),
        ("base", fx.upscale(b.base, 2)),
        ("mat_1x", b.mat[..., None]),
        ("compare", np.hstack([fx.load_v2("lit"), frame])),
    ]:
        rp.d.png(rp.OUT / f"xian2_{name}.png", image)


def encoder(path):
    # Lossless RGB also keeps the static areas byte-identical after MP4 decode.
    return subprocess.Popen(
        [
            fx.FFMPEG,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            str(fx.FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def verify(path, expected):
    digest = sha256()
    with subprocess.Popen(
        [fx.FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    ) as decoder:
        while data := decoder.stdout.read(1048576):
            digest.update(data)
    if decoder.returncode or digest.digest() != expected.digest():
        raise ValueError(f"Decoded pixels differ in {path.name}")
    print(path.name, "decoded RGB verified", digest.hexdigest()[:16], flush=True)


def main():
    b = bake()
    scene = Animation(b)
    first = scene.frame(0)
    if "--preview" in sys.argv:
        preview(first)
        return
    paths = [rp.OUT / f"xian2_fx_{name}.mp4" for name in ("loop", "zoom")]
    hashes = [sha256(), sha256()]
    changed = np.zeros_like(scene.static)
    outline = b.lines[0]
    steps, diffs = [], []
    previous = first
    with encoder(paths[0]) as movie, encoder(paths[1]) as zoom:
        for i in range(fx.N + 1):
            frame = scene.frame(i) if i else first
            if not np.array_equal(frame[outline], b.base[outline]):
                raise ValueError(f"Outline shifted at {i}")
            if i:
                changed |= (frame != first).any(axis=-1)
                delta = abs(frame.astype(np.int16) - previous)
                steps.append(np.bincount(b.mat[delta.any(axis=2)], minlength=4))
                diffs.append([delta[b.mat == tag].mean() for tag in range(4)])
            if i == fx.N:
                if not np.array_equal(frame, first):
                    raise ValueError("Loop seam differs from frame zero")
                break
            for stream, digest, pixels in zip(
                (movie, zoom), hashes, (fx.upscale(frame, 2), closeups(frame))
            ):
                data = pixels.tobytes()
                stream.stdin.write(data)
                digest.update(data)
            previous = frame
    if movie.returncode or zoom.returncode:
        raise RuntimeError("MP4 encoding failed")
    changed_water = changed[scene.water.pool]
    for mask in [scene.water.spring, ~scene.water.spring]:
        if not changed_water[mask].any():
            raise ValueError("Missing stream or pool motion")
    for owner, (loc, _) in b.lights.items():
        source = (b.plate.owner == owner) & (b.mat == fx.FIRE)
        if not changed[source].any() or not changed[loc].any():
            raise ValueError(f"Static flame or local illumination for {owner}")
    if np.any(changed & scene.static) or not np.min(steps, axis=0).all():
        raise ValueError("Check static pixels and material motion")
    print(
        "Changed pixels by ID",
        np.bincount(b.mat[changed]),
        "minimum per interval",
        np.min(steps, axis=0),
    )
    print("Static", scene.static.sum(), "changed", (changed & scene.static).sum())
    print("Mean RGB step by ID", np.round(np.mean(diffs, axis=0), 3), "wrap", np.round(diffs[-1], 3))
    print("Frame 36 equals frame 0. All silhouettes stable.", flush=True)
    for path, digest in zip(paths, hashes):
        verify(path, digest)
    stills(b, first)


if __name__ == "__main__":
    main()
