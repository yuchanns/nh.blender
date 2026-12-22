"""Bake the dungeon once and preview the Soluna-style FX passes in NumPy.

From the workspace root:
taskpolicy -a /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 --python shots/nh-blender/render_fx.py

pixel_v3_mat_1x.png is R8, sampled as unfiltered byte IDs:
0 = static (including ink), 1 = pool, 2 = fall / jet / spray, 3 = flame.
The lit plate includes nominal lamp light. Add only the departure from unity
at runtime. Height, emitter ownership and lamp responses stay in memory.
All animation runs on the 800 x 450 grid before nearest-neighbor scaling.
"""

import subprocess
import sys
from copy import copy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_pixel as rp

OUT = rp.OUT
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FPS, N = 12, 36
TAU = 2 * np.pi
POOL, FALL, FIRE = 1, 2, 3
BOWL, TORCH_L, TORCH_R, BENCH, CRATE, FLOOR, ALTAR, LOWER_L, LOWER_R = range(9)
# Only flame lamps from illuminate(), in world space. The shelf, treasure,
# potions and door also cast warm light but have no flame.
AMBER = (1, 0.61, 0.175)
GOLD = (1, 0.68, 0.218)
LAMPS = [
    ((0.58, -1.39, 0.91), 1.29, 1.14, AMBER),
    ((0.37, -3.48, 1.48), 0.95, 1.11, AMBER),
    ((4.5, -0.36, 1.49), 1.06, 1.19, AMBER),
    ((1.65, -1.83, 0.89), 0.32, 0.56, GOLD),
    ((0.53, -2.68, 0.88), 0.53, 0.72, GOLD),
    ((3.13, -0.65, 0.42), 0.58, 0.85, GOLD),
    ((10.72, -1.05, 0.98), 1.09, 1.2, (1, 0.47, 0.055)),
    ((10.31, -1.21, 0.47), 0.45, 0.97, AMBER),
    ((11.24, -1.25, 0.48), 0.51, 1.05, AMBER),
]
# These v2 projection calls place hand-painted halos, not scene geometry.
HALOS = [
    ((0.4, -1.39, 0.87), 23, (98, 43, 8), BOWL),
    ((0.31, -3.48, 1.48), 16, (102, 54, 12), TORCH_L),
    ((4.5, -0.31, 1.48), 16, (102, 54, 12), TORCH_R),
    ((10.33, -0.92, 0.86), 13, (112, 52, 8), ALTAR),
    ((11.12, -0.92, 0.86), 13, (112, 52, 8), ALTAR),
    ((9.49, -1.74, 0.94), 14, (7, 32, 42), None),
]


def material_ids(p, lines):
    # "hot" on seals and "glint" on bottles/foliage must remain static.
    mat = np.zeros_like(p.mat, np.uint8)
    fountain = p.is_kind("fountain")
    mat[fountain & p.is_mat("water")] = POOL
    mat[fountain & p.is_mat("spray glint foam")] = FALL
    mat[p.is_kind("flame") & p.is_mat("fire hot ember")] = FIRE
    mat[lines[0] | lines[1]] = 0
    return mat


def bake_lighting(p, lines, albedo, mat):
    """Reuse v2 lighting, recording the actual shadow samples on its single pass."""
    emit = rp.emission(p, albedo)
    wet = p.is_kind("fountain") & p.is_mat("water spray glint foam")
    water_source = np.where(wet[..., None], emit, 0).astype(np.float32)
    emit[wet | (mat == FIRE)] = 0
    # Keep the original plate intact for the moonbeam, motes and other projections.
    static = copy(p)
    deferred = {pos for pos, *_ in HALOS}

    def static_project(pos):
        if pos in deferred:
            deferred.remove(pos)
            return -10000, -10000
        return p.project(pos)

    static.project = static_project
    responses = {}
    centers = {center: i for i, (center, *_) in enumerate(LAMPS)}

    def visibility(direction, distance, mask):
        vis = p.visibility(direction, distance, mask)
        if direction.ndim == 1:
            return vis
        # Undo the ray bias at one known point to identify the source, independent
        # of the order of the private lamps list in render_pixel.illuminate.
        origin = p.pos[0, 0] + direction[0, 0] * (distance[0, 0] + 0.022)
        lamp = centers.get(tuple(np.round(origin.astype(float), 2)))
        if lamp is None:
            return vis
        center, radius, power, color = LAMPS[lamp]
        dist = distance + 0.022
        xx, yy = p.project(center)
        r2 = (p.cols - xx) ** 2 + (p.rows - yy) ** 2
        here = np.where(p.live & (dist < 2.35 * radius) & (r2 < 60**2) & (mat == 0) & ~lines[0])
        r = dist[here] / radius
        falloff = (1 - (r / 2.35) ** 2) ** 2 / (1 + 0.6 * r**2)
        nl = np.maximum(rp.dot(p.n[here], direction[here]), 0)
        strength = power * falloff * (0.16 + (0.2 + 0.8 * vis[here]) * nl)
        strength *= np.clip((60 - np.sqrt(r2[here])) / 22, 0, 1)
        strength *= 0.73 + 0.27 * p.ao[here]
        strength[p.is_kind("fountain plant altar")[here]] *= 0.71
        strength[p.plant[here]] *= 0.54
        response = (albedo[here] * 0.72 + 41) * strength[:, None] * color
        responses[lamp] = (here, response)
        return vis

    static.visibility = visibility
    lit = rp.illuminate(static, albedo, emit)
    if len(responses) != len(LAMPS) or deferred:
        raise ValueError(f"Missing lamps or halos: {responses.keys()}, {deferred}")
    lit = rp.motes(p, lit, lines)
    # First-order display response of the v2 exponential highlight shoulder.
    for here, response in responses.values():
        response *= np.clip((259.0 - lit[here]) / 49, 0, 1)
    for tag in (POOL, FALL, FIRE):
        mask = mat == tag
        lit[mask] = rp.byte(np.median(lit[mask], axis=0))
    # Reconstitute the diffuse blue spill at runtime. Its flux stays constant
    # outside the wet mask; only the specular bloom travels with the ripples.
    spill = sum(rp.d.blur(water_source, r) * gain for r, gain in [(2, 0.43), (6, 0.46), (15, 0.52)])
    return lit, responses, spill


def load_v2(name):
    raw = subprocess.check_output(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(OUT / f"pixel_v2_{name}.png"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    img = np.frombuffer(raw, np.uint8).reshape(2 * rp.H, 2 * rp.W, 3)
    return img[::2, ::2]


def bake():
    geo = rp.Geometry()
    geo.build()
    p = rp.Plate(geo)
    lines = rp.linework(p)
    outline = lines[0]
    mat = material_ids(p, lines)
    albedo = rp.paint(p, lines)
    for tag, name in [(POOL, "water"), (FALL, "spray"), (FIRE, "fire")]:
        albedo[mat == tag] = rp.RAMP[rp.INDEX[name], 1]
    base = rp.ink(albedo, lines)
    reference = load_v2("base")
    if not np.array_equal(base[mat == 0], reference[mat == 0]):
        raise ValueError("Static albedo changed outside the effect masks")
    if np.any(
        outline & rp.shift(outline, (1, 0)) & rp.shift(outline, (0, 1)) & rp.shift(outline, (1, 1))
    ):
        raise ValueError("Found a solid two-pixel outline block")
    lit, lamps, spill = bake_lighting(p, lines, albedo, mat)
    # Keep the pre-ink version of this same plate in memory so animated
    # light goes under the crease ink, as in render_pixel.main.
    for suffix, image in [
        ("1x", base),
        ("mat_1x", mat[..., None]),
        ("lit_static_1x", rp.ink(lit, lines)),
    ]:
        rp.d.png(OUT / f"pixel_v3_{suffix}.png", image)
    print("Material counts", np.bincount(mat.ravel()), "outline", outline.sum(), flush=True)
    return p, lines, mat, lit, lamps, spill, reference


def hash12(x, y):
    # Sakura's hash with the same x,y,x swizzle.
    a, b = (x * 0.1031) % 1, (y * 0.1031) % 1
    s = a * (b + 33.33) + b * (a + 33.33) + a * (a + 33.33)
    return ((a + b + 2 * s) * (a + s)) % 1


def noise(x, y, period):
    """Tile the lattice before interpolation so the scrolling axis wraps."""
    i, j = np.floor(x), np.floor(y)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    a, b = i % period, (i + 1) % period
    lo = hash12(a, j) * (1 - u) + hash12(b, j) * u
    hi = hash12(a, j + 1) * (1 - u) + hash12(b, j + 1) * u
    return lo * (1 - v) + hi * v


class Water:
    def __init__(self, p, mat, outline):
        self.pool = np.where(mat == POOL)
        self.fall = np.where(mat == FALL)
        self.height = p.pos[:, :, 2] * p.pitch * p.rotation[2, 1]
        self.wet = p.is_mat("water")
        self.window = p.is_mat("pane sky") & ~outline
        self.candles = (mat == FIRE) & (p.pos[:, :, 0] > 10)
        self.center, _ = p.project((9.487, -1.739, 0.45))
        self.window_x = round(np.median(p.cols[self.window]))
        self.candle_x = round(np.median(p.cols[self.candles & (p.pos[:, :, 0] < 10.7)]))
        self.fall_z = p.pos[self.fall][:, 2]
        self.hits = []

    def reflect(self, rgb, dx):
        y, x = self.pool
        step = np.arange(1, 140)
        qy = y[:, None] - step
        qx = (x + dx)[:, None]
        z = self.height
        delta = z[qy, qx] - z[self.pool][:, None] - step * 0.5
        hit = ~self.wet[qy, qx] & (delta >= -0.25) & (delta < 6)
        idx = hit.argmax(axis=1)
        refl = rgb[y - step[idx], x + dx].copy()
        refl[~hit.any(axis=1)] = [58, 155, 196]
        refl *= [0.34, 0.78, 0.91]

        # Both light sources project to the right of both basins. Search two
        # tilted facets as well, keeping the row displacement and sampling
        # this frame's pixels, including the small moving candle cores.
        def reflect_light(target, column, offset, tint):
            sx = qx + column - self.center - offset
            valid = target[qy, sx] & (z[qy, sx] > z[self.pool][:, None])
            found = valid.any(axis=1)
            sy = y - step[valid.argmax(axis=1)]
            refl[found] = rgb[sy[found], sx[found, 0]] * tint
            return found

        cool = reflect_light(self.window, self.window_x, -7, [0.38, 0.81, 0.99])
        warm = reflect_light(self.candles, self.candle_x, 12, [1.0, 0.85, 0.64])
        self.hits.append(((cool & ~warm).sum(), warm.sum()))
        return refl, warm

    def draw(self, rgb, emission, t):
        y, x = self.pool
        u, v = y + x * 0.5, y - x * 0.5
        w1 = np.sin(y * 0.85 + TAU * t - u * 0.06)
        w2 = noise(u * 0.08 - 3 * t, y * 0.45, 3)
        dx = np.floor(w1 * 0.9 + (w2 - 0.5) * 0.8 + 0.5).astype(int)
        refl, warm = self.reflect(rgb, dx)
        band = ((y * 0.34 + w2 * 0.6 - t) % 1 >= 0.72)[:, None]
        mix = np.where(warm[:, None], 0.23 + band * 0.56, 0.56 - band * 0.30)
        base = rgb[self.pool] * [0.65, 0.76, 0.88]
        c = base * (1 - mix) + refl * mix + band * [5, 51, 43]
        crest = noise(u * 0.35 - 7 * t, y * 1.3 + np.sin(u * 0.25) * 0.8, 7) > 0.80
        c[crest] = c[crest] * 1.31 + refl[crest] * 0.24 + [35, 26, 14]
        spark = hash12(np.floor(u * 0.5 - 6 * t) % 6 + 0.5, np.floor(v * 0.5) + 0.5) > 0.985
        c[spark] = [222, 255, 250]
        rgb[self.pool] = c
        emission[self.pool] = np.maximum(c - [78, 193, 198], 0)

        y, x = self.fall
        k = hash12(x, 7.0)
        a = noise(y * 0.11 - 10 * t, x * 0.8 + k * 13, 10)
        b = noise(y * 0.23 - 30 * t + 5, x * 0.5, 30)
        streak = (a >= 0.58) * 0.45 + (b >= 0.80) * 0.35
        c = rgb[self.fall] * (0.56 + 0.84 * streak[:, None])
        c += (0.14 + 0.16 * streak[:, None]) * [40, 216, 255]
        c += a[:, None] * [40, 21, 20] + streak[:, None] * [81, 38, 23]
        foam = (self.fall_z < 0.33) & (b > 0.55)
        c[foam] = [212, 254, 255]
        rgb[self.fall] = c
        emission[self.fall] = np.maximum(c - [58, 144, 160], 0)


def flicker(t):
    # Each light has its own phase; the wick and its surroundings share it.
    a = np.arange(len(LAMPS)) * 2.39996
    phase = TAU * t
    return (
        1
        + 0.085 * np.sin(phase * 3 + a)
        + 0.064 * np.sin(phase * 5 - 1.7 * a + 0.7)
        + 0.043 * np.sin(phase * 9 + 2.1 * a + 1.9)
        + 0.027 * np.sin(phase * 13 - a)
    )


class Flames:
    def __init__(self, p, mat, lines):
        self.ink = lines[0] | lines[1]
        self.mask = mat == FIRE
        self.y, self.x = np.where(self.mask)
        y, x = self.y, self.x
        owner = p.owner[self.mask]
        # Estimate the wall hidden by each emitter from adjacent clean pixels
        # on the same scanline. It is exposed only when a tongue sways away.
        bg_y, bg_x = np.where(self.mask)
        for row in np.unique(y):
            at = y == row
            clean = np.flatnonzero(~self.mask[row] & ~self.ink[row])
            bg_x[at] = clean[np.abs(clean[:, None] - x[at]).argmin(axis=0)]
        self.background = bg_y, bg_x

        centers = np.array([pos for pos, *_ in LAMPS])
        self.lamp = np.empty_like(owner)
        self.h = np.empty_like(owner)
        self.level = np.empty(len(y))
        self.edge = np.empty(len(y))
        # Use the projected ribbons, including occlusion between the tongues.
        for part in np.unique(owner):
            m = owner == part
            pos = p.pos[y[m], x[m]].mean(axis=0)
            lamp = np.linalg.norm(centers - pos, axis=1).argmin()
            if pos[0] > 10 and pos[2] > 0.65:
                lamp = ALTAR
            self.lamp[m] = lamp
            height = np.ptp(y[m]) + 1
            self.h[m] = height
            self.level[m] = (y[m].max() - y[m]) / height
            for row in np.unique(y[m]):
                r = m & (y == row)
                left, right = x[r].min(), x[r].max()
                self.edge[r] = abs(2 * x[r] - left - right) / (right - left + 1)
        self.phase = owner * 2.4
        self.seeds = np.bincount(self.lamp, minlength=len(LAMPS))

    def draw(self, rgb, emission, t, power):
        y, x, h, u = self.y, self.x, self.h, self.level
        angle = TAU * t
        gain = power[self.lamp]
        # Scroll towards decreasing screen y. The fine octave breaks up the
        # contour of the hot core without filtering a single silhouette pixel.
        rise = noise(y * 0.23 + 9 * t, x * 0.34, 9)
        fine = noise(y * 0.42 + 15 * t, x * 0.72, 15)
        heat = 1.26 - 0.82 * u - 0.57 * self.edge + 0.69 * (rise - 0.5)
        heat += 0.3 * (fine - 0.5) + (gain - 1) * 0.85
        small = h <= 5
        heat[small] = (0.92 - 0.61 * u + 0.76 * (rise - 0.5) + gain - 1)[small]
        sway = np.sin(angle * 2 + self.phase + u * 2.1) + 0.52 * np.sin(
            angle * 5 - u * 3 + self.phase
        )
        offset = np.rint(sway * u**1.55 * np.minimum(3.1, h * 0.14)).astype(int)
        tx = x + offset
        free = ~self.ink[y, tx] & ((heat > 0.12) | (u < 0.62) | small)
        palette = np.array([[224, 54, 14], [255, 145, 17], [255, 248, 154]])
        color = palette[np.digitize(heat, [0.43, 0.87])] * (0.58 + 0.42 * gain[:, None])
        rgb[self.mask] = rgb[self.background]
        # Overlapping tongues keep the hottest sample, independent of draw order.
        at = y[free], tx[free]
        rgb[at] = 0
        np.maximum.at(rgb, at, color[free])
        np.maximum.at(emission, at, color[free] * [1.0, 0.69, 0.26])
        # Some candle ribbons cover just one cell. Let the hot core kindle
        # a one-pixel orange tip without painting over wax or stone outlines.
        wick = (h <= 2) & (self.lamp > TORCH_R) & (u == (h - 1) / h)
        tip_x = x + np.rint(sway * 0.45).astype(int)
        tip = wick & (rise + gain > 1.42) & ~self.ink[y - 1, tip_x] & ~self.mask[y - 1, tip_x]
        tip_at = y[tip] - 1, tip_x[tip]
        rgb[tip_at] = palette[1] * (0.56 + 0.44 * gain[tip, None])
        emission[tip_at] = rgb[tip_at] * [1.0, 0.69, 0.26]
        return at


def distance_squared(p, mask):
    """Exact screen distance to a visible flame, capped outside its neighborhood."""
    dist = np.full(mask.shape, 100**2)
    for y, x in zip(*np.where(mask)):
        rect = np.s_[y - 70 : y + 71, x - 70 : x + 71]
        d2 = (p.rows[rect] - y) ** 2 + (p.cols[rect] - x) ** 2
        np.minimum(dist[rect], d2, out=dist[rect])
    return dist


class Compositor:
    def __init__(self, p, lines, mat, lit, lamps, spill):
        self.mat, self.lit, self.lamps = mat, lit, lamps
        self.lines = lines
        self.fire = Flames(p, mat, lines)
        self.water = Water(p, mat, lines[0])
        self.wet = (mat == POOL) | (mat == FALL)
        self.far = distance_squared(p, mat == FIRE) > 64**2
        self.halos = []
        for pos, radius, tint, lamp in HALOS:
            x, y = p.project(pos)
            r2 = (p.cols - x) ** 2 + (p.rows - y) ** 2
            weights = np.exp(-r2 / radius**2)
            if lamp is None:
                spill += weights[:, :, None] * tint
            else:
                at = np.where(weights > 0.001)
                self.halos.append((at, weights[at][:, None] * tint, lamp))
        self.spill = spill
        self.spill[self.wet] *= 0.22
        self.bloom_weight = np.ones_like(p.ao)
        self.bloom_weight[p.plant] = 0.54
        self.bloom_weight[p.is_mat(rp.GLASS)] = 0.42
        self.bloom_weight[p.is_mat("brew")] = 0.17
        self.bloom_weight[p.is_mat("star gold")] = 0.68
        print("Visible flame pixels per lamp", self.fire.seeds, flush=True)

    def frame(self, index):
        t = index / N
        power = flicker(t)
        rgb = self.lit.astype(np.float32)
        for lamp, (at, response) in self.lamps.items():
            rgb[at] += response * (power[lamp] - 1)

        emission = np.zeros_like(rgb)
        tongues = self.fire.draw(rgb, emission, t, power)
        self.water.draw(rgb, emission, t)
        # Confine fast specular bloom to water. The surrounding stone receives
        # the constant diffuse component even as the glints change position.
        water = np.zeros_like(rgb)
        water[self.wet] = emission[self.wet]
        emission[self.wet] = 0
        bloom = sum(rp.d.blur(emission, r) * gain for r, gain in [(2, 0.43), (6, 0.46), (15, 0.52)])
        for at, halo, lamp in self.halos:
            bloom[at] += halo * power[lamp]
        bloom[self.far] = 0
        bloom[tongues] *= 0.28
        bloom += self.spill
        bloom[self.wet] += rp.d.blur(water, 1)[self.wet] * 0.72
        rgb += bloom * self.bloom_weight[..., None] * np.maximum(0.18, 1 - rgb / 315)
        return rp.ink(rp.byte(rgb), self.lines)


def upscale(image, factor):
    return image.repeat(factor, axis=0).repeat(factor, axis=1)


def zoom(image):
    # Two simultaneous 2x close-ups avoid losing the opposite corner of
    # the dungeon or introducing a pan/cut on the loop boundary.
    return upscale(np.hstack((image[27:252, 155:355], image[166:391, 482:682])), 4)


def encoder(filename):
    return subprocess.Popen(
        [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(OUT / filename),
        ],
        stdin=subprocess.PIPE,
    )


def main():
    p, lines, mat, lit, lamps, spill, reference = bake()
    fx = Compositor(p, lines, mat, lit, lamps, spill)
    outline = lines[0]
    distant = fx.far & (mat == 0)
    changed = np.zeros_like(distant)
    diffs = []
    steps = []
    previous = None
    with encoder("fx_loop.mp4") as full, encoder("fx_zoom.mp4") as close:
        for i in range(N + 1):
            frame = fx.frame(i)
            if not np.array_equal(frame[outline], reference[outline]):
                raise ValueError(f"Lighting altered the silhouette at frame {i}")
            if i == 0:
                first = frame
                rp.d.png(OUT / "fx_frame0.png", upscale(first, 2))
            else:
                changed |= np.any(frame != first, axis=2)
                delta = abs(frame.astype(np.int16) - previous)
                diffs.append(delta[mat != 0].mean())
                steps.append(np.bincount(mat[delta.any(axis=2)], minlength=4))
            if i == N:
                if not np.array_equal(first, frame):
                    raise ValueError("Loop endpoint does not match frame zero")
                break
            full.stdin.write(upscale(frame, 2).tobytes())
            close.stdin.write(zoom(frame).tobytes())
            previous = frame
    if full.returncode or close.returncode:
        raise RuntimeError(f"Encoder failure: {full.returncode}, {close.returncode}")
    counts = np.bincount(mat[changed], minlength=4)
    hits = np.array(fx.water.hits)
    if np.any(changed & distant) or not np.all(np.min(steps, axis=0)[1:]) or not hits.all():
        raise ValueError("Check motion, reflection hits and distant surfaces")
    print("Changed pixels by material", counts, "minimum per step", np.min(steps, axis=0))
    print("Far static", distant.sum(), "changed", (distant & changed).sum())
    print("Upward hits (window, candle)", hits.min(axis=0), hits.max(axis=0))
    print(
        "Mean absolute FX delta: min / median / max / wrap",
        min(diffs),
        np.median(diffs),
        max(diffs),
        diffs[-1],
    )
    print("Endpoint and all silhouettes match", flush=True)


if __name__ == "__main__":
    main()
