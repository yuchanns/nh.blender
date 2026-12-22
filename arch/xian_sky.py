"""Paint a distant, screen-space dawn and animate banks of cloud below the cliffs."""

from random import Random

import numpy as np

from render_pixel import H, W, byte, color_bytes

Y, X = np.mgrid[:H, :W]
RNG = Random(317)


def color(code):
    return np.asarray(color_bytes(code), np.float32)


def mix(a, b, f):
    return a + (b - a) * np.clip(f, 0, 1)[..., None]


def gradient(keys):
    y, colors = zip(*keys)
    channels = np.asarray([color(c) for c in colors]).T
    return np.stack([np.interp(Y, y, ch) for ch in channels], axis=2).astype(np.float32)


def mountain(rgb, cx, tip, width, foot, ink, wash):
    # Broken ridges narrow to vertical pillars, then dissolve into the cloud shelf.
    h = foot - tip
    x = np.arange(W)
    profile = np.zeros(W)
    for i in range(11):
        u = RNG.uniform(-0.83, 0.83) if i else 0
        peak = RNG.uniform(0.49, 0.96) * (1 - abs(u) * 0.65) if i else 1
        w = width * RNG.uniform(0.13, 0.52)
        profile = np.maximum(profile, peak / (1 + (abs(x - cx - u * width) / w) ** 2.58))
    for spacing, amp in [(10, 4), (4, 2), (1, 1.3)]:
        knots = np.arange(0, W + spacing, spacing)
        profile += np.interp(x, knots, [RNG.uniform(-amp, amp) / h for _ in knots])
    top = np.rint(foot - profile * h)
    inside = (Y >= top) & (Y < foot)
    offset = Y - top
    ridge = top.take(np.clip((X + 0.109 * offset + 2.4 * np.sin(Y / 22)).astype(int), 0, W - 1))
    dark = (ridge > top + 2) | (np.sin((X + 0.12 * Y) / 6) + np.cos(X / 3 + 0.053 * Y) > 0.72)
    facets = mix(color(ink), color(wash), np.where(dark, 0.03, 0.41))
    facets[(offset <= 1) & ~dark] = color(wash)
    veil = 1 - np.clip((foot - Y) / h * 1.54, 0, 1)
    rgb[inside] = mix(facets, rgb, veil)[inside]


def dawn():
    rgb = gradient(
        [
            (0, "8bcfe0"),
            (43, "ffd2bb"),
            (89, "ffe3a5"),
            (129, "fff3c7"),
            (191, "acd9e6"),
            (299, "aed3ea"),
            (449, "8bb8db"),
        ]
    )
    # The hill silhouettes and the disc belong to the static sky.
    r = np.hypot(X - 534, Y - 67)
    rgb = mix(rgb, color("fff3a3"), np.exp(-((r / 112) ** 2)) * 0.69)
    rgb[r < 31] = color("fff7bb")
    rgb[r < 26] = color("fffde0")
    for i in range(57):
        x, y = RNG.randint(0, W), RNG.randint(7, 117)
        width = RNG.randint(12, 83)
        for j in range(4):
            u = x + RNG.randint(-width, width)
            v = y + RNG.randint(-2, 3)
            a = RNG.randint(7, width)
            region = np.s_[v : v + RNG.choice([1, 1, 2]), max(u - a, 0) : max(u + a, 0)]
            rgb[region] = rgb[region] * 0.75 + color("fff9da") * 0.25
    for params in [
        (80, 77, 124, 167),
        (229, 71, 106, 154),
        (438, 90, 88, 171),
        (602, 82, 103, 169),
        (719, 47, 111, 166),
        (799, 76, 71, 171),
    ]:
        mountain(rgb, *params, "d49eab", "ffd1b1")
    for params in [
        (2, 59, 70, 220),
        (147, 101, 88, 203),
        (468, 121, 68, 208),
        (648, 98, 78, 209),
        (772, 87, 108, 227),
    ]:
        mountain(rgb, *params, "9b9ec3", "eac8c5")
    for params in [(56, 112, 68, 279), (5, 141, 97, 297), (740, 158, 73, 286), (816, 120, 65, 309)]:
        mountain(rgb, *params, "648db0", "b4cdd7")
    for x, y, s in [
        (418, 62, 1),
        (437, 55, 2),
        (461, 51, 1),
        (64, 82, 1),
        (78, 77, 1),
        (650, 57, 1),
        (663, 52, 1),
    ]:
        for j in range(6 * s):
            dy = round(2.9 * s * (1 - (1 - j / (6 * s)) ** 3))
            rgb[y - dy : y - dy + s, x - j : x - j + s] = color("986477")
            rgb[y - dy + 1 : y - dy + s + 1, x + j : x + j + s] = color("986477")
    return byte(rgb)


def swell(level, scale):
    # Build lobes at three scales; lower envelopes avoid a string of uniform circles.
    x = np.arange(-40, W + 40)
    top = np.full_like(x, level, dtype=float)
    for size, count in [(68, 17), (27, 49), (11, 104)]:
        anchors = top.copy()
        for _ in range(count):
            i = RNG.randrange(len(x))
            radius = RNG.uniform(size * 0.53, size * 1.44) * scale
            u = (x - x[i]) / radius
            peak = anchors[i] + radius * RNG.uniform(0.02, 0.29)
            arc = peak - radius * RNG.uniform(0.24, 0.71) * np.sqrt(np.maximum(0, 1 - u**2))
            top = np.where(abs(u) < 1, np.minimum(top, arc), top)
    return np.convolve(np.pad(top, 2, mode="edge"), [0.09, 0.19, 0.44, 0.19, 0.09], mode="valid")


class CloudBank:
    def __init__(self, y, scale, colors, phase):
        self.phase = phase
        self.colors = [color(c) for c in colors]
        crest = swell(y, scale)
        shade = swell(y + 27 * scale, scale * 0.85)
        self.edges = np.stack(
            [
                crest,
                crest + scale * 4,
                np.maximum(crest + scale * 9, shade),
                np.maximum(crest + scale * 23, shade + scale * 12),
            ]
        )
        self.rows = slice(max(0, int(crest.min()) - 4), H)
        self.wind = scale * 15
        self.depth = scale * 58

    def paint(self, rgb, mask, t):
        # Advect two copies one cycle apart and crossfade their heights, not RGB.
        # At the join both height and velocity agree. Rasterize once at the end.
        a = (t + self.phase) % 1
        x = np.arange(W) + 40

        def moving(phase):
            u = x - phase * self.wind
            i = np.floor(u).astype(int)
            return self.edges[:, i] + (u - i) * (self.edges[:, i + 1] - self.edges[:, i])

        blend = a * a * (3 - 2 * a)
        heights = moving(a) * (1 - blend) + moving(a - 1) * blend
        heights += 1.77 * np.sin(np.pi * 2 * a - x / 23)
        y = Y[self.rows]
        layers = (y >= heights[0]).astype(int)
        for line in heights[1:]:
            layers += y >= line
        bank = layers > 0
        colors = np.array(self.colors)[layers - 1]
        colors = mix(colors, self.colors[-1], (y - heights[0] - 9) / self.depth)
        rgb[self.rows][bank] = byte(colors[bank])
        mask[self.rows] |= bank


class Sky:
    def __init__(self):
        RNG.seed(317)
        self.still = dawn()
        far = ("fff6d6", "ffe8cd", "ead3dc", "c6cae2")
        mid = ("fff8e6", "ffebdc", "d2d7ed", "a2c6e0")
        low = ("fffbed", "e6f6fc", "cce6f2", "a6c7e7")
        self.banks = [
            CloudBank(y, s, colors, phase)
            for y, s, colors, phase in [
                (163, 0.52, far, 0.23),
                (189, 0.62, mid, 0.82),
                (234, 0.92, mid, 0.59),
                (279, 0.89, low, 0.15),
                (326, 1.21, low, 0.76),
                (378, 1.34, low, 0.35),
                (426, 1.23, low, 0.06),
                (465, 1.47, low, 0.68),
            ]
        ]

    def frame(self, t):
        rgb = self.still.copy()
        sea = np.zeros((H, W), bool)
        for i, bank in enumerate(self.banks):
            bank.paint(rgb, sea, t if i else 0)
        return rgb, sea
