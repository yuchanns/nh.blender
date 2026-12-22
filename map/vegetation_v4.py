"""Granite, moss, bark and native-size leaf sprays for the dimetric grove."""

from functools import lru_cache
from math import pi, sin
from random import Random

import numpy as np
import render_fx as fx
import render_pixel as rp
import xian2_pixel as px
from xian2_pixel import albedo as original_albedo


@lru_cache(None)
def palette(words):
    return np.array([tuple(bytes.fromhex(c)) for c in words.split()], np.uint8)


def albedo(p, lines):
    base = original_albedo(p, lines)
    wood = p.is_kind("pine maple ginkgo")
    x, y, z = p.pos[wood].T
    # Long, staggered ridges follow the trunk. Narrow runs of sapwood catch the sun.
    ridge = fx.noise((x + y) * 23 + 0.56 * np.sin(z * 7), z * 3.25, 53)
    facing = p.n[wood] @ [-0.6, -0.65, 0.49]
    bark = np.digitize(0.5 * facing + 0.84 * ridge, [0.16, 0.48, 0.77, 0.98])
    base[wood] = palette("422731 653339 894534 a65e3b c9844b")[bark]
    base[wood & lines[2]] = (176, 100, 58)

    land = p.is_kind("cliffs") | (p.is_kind("garden") & p.is_mat("rock"))
    soil = p.is_mat("silhouette")[land]
    x, y, z = p.pos[land].T
    n = p.n[land]
    fine = fx.noise(x * 13 + z * 4, y * 14 - z * 6, 47)
    field = fx.noise(x * 1.44 + y * 0.32, y * 1.58, 31)
    tufts = 0.6 * field + 0.25 * fx.noise(x * 6, y * 5, 41) + 0.15 * fine
    # The same patch can climb a ledge, but only in damp horizontal seams.
    moss = tufts + 0.29 * (n[:, 2] - 1) + 0.035 * np.sin(y * 4 + x * 2)
    tone = (
        n @ [-0.36, 0.145, 0.75]
        + 0.39 * (fine - 0.5)
        + 0.26 * (field - 0.5)
        + 0.26 * (p.ao[land] - 0.76)
    )
    stone = np.digitize(tone, [-0.19, 0.19, 0.41, 0.61, 0.78, 0.93])
    rock = palette("303953 424c62 596071 72777c 888b88 9fa193 b6b5a0")[stone]
    rock[lines[2][land]] = (167, 177, 162)
    earth = palette("6b4d46 855c43 a97750 b4875b")[
        np.digitize(fine * 0.45 + field * 0.55, [0.23, 0.37, 0.56])
    ]
    grass = palette("264842 395e36 587c36 7c9937 9eae42 b3bd51")[
        np.digitize(moss + 0.23 * (fine - 0.5), [0.24, 0.36, 0.47, 0.6, 0.77])
    ]
    rock[soil] = earth[soil]
    turf = (soil & (tufts > 0.37)) | (~soil & (moss > 0.55) & (n[:, 2] > 0.39))
    rock[turf] = grass[turf]
    base[land] = rock

    # Pick out a few lighter cushions on the old path and spring moss. Keep
    # their original silhouette so the spray and reflection samples stay put.
    cushion = p.plant & np.isin(p.group, ("floor", "fountain"))
    x, y, z = p.pos[cushion].T
    flecks = fx.noise(x * 16 + z * 8, y * 14, 21)
    grade = 0.41 * p.n[cushion, 2] + 0.38 * flecks + 0.2 * p.ao[cushion]
    base[cushion] = HERB[np.digitize(grade, [0.24, 0.45, 0.61, 0.71, 0.83, 0.92])]
    return base


# Each stamp describes a single spray from its lower shadow to its sunward edge.
# Only adjacent entries of a ramp appear in any given spray.
RAMPS = {
    "pine": palette("122736 11363c 155049 1a6958 338661 5caa71 92be72"),
    "maple": palette("411d32 692332 992333 c22c2d dc4029 f35829 ff8837"),
    "ginkgo": palette("543035 80412a a96222 c88925 e5ae30 f4cb47 f8de76"),
    "box": palette("142e36 1b443e 2d5e3e 46803f 65983e 89ae44 abbf5b"),
    "jade": palette("112938 143b40 19544a 267158 388863 5a9f68 83b56b"),
}
NEEDLES = (
    ("....3.2..", ".3.33322.", "223322122", ".1211111.", "...00.0.."),
    ("..3...2.", ".332.32.", "23223221", "1211211.", "..0110.."),
    ("..3..3...", "233.322.2", ".2222122.", "1112111..", "..0..0..."),
    (".3..2.", "332321", ".2221.", ".101.."),
    ("...3..", ".2332.", "221122", ".110.."),
)
LEAVES = (
    ("..33..2.", ".332232.", "23222212", ".222111.", ".121211.", ".01.00.."),
    ("...3...", ".233.2.", "3322321", ".22221.", "2112111", ".110.0.", "..0...."),
    ("..33..", ".3322.", "221221", ".2111.", ".01.0."),
    (".3...", "333.2", ".2221", "2111.", ".01.."),
    ("..33..", "23322.", ".22122", "21111.", ".1..0."),
)
FANS = (
    ("...3..", "33.33.", "233222", ".2221.", ".1211.", "..01.."),
    (".33.2..", "332233.", ".222221", "22111..", ".110.0."),
    ("..33.", "23223", ".2221", ".111.", "..0.."),
)


@lru_cache(None)
def stencil(shape, flip):
    w, h = len(shape[0]), len(shape)
    return [
        (i - w // 2, j - h // 2, int(c))
        for j, row in enumerate(shape)
        for i, c in enumerate(row[::-1] if flip else row)
        if c != "."
    ]


REED = palette("193333 224638 366333 568132 7da938 a8c946 cbe46b")
GRASS = palette("314532 4b672e 6a812e 839a31 9ead3b b5c34c d4d876")
HERB = palette("173836 235539 3b763b 609938 8fba3d b4d654 d8e779")
STONE = palette("293143 474e5c 636670 909187 b2b39c cac7aa")


BLOOM = {
    "pink": palette("752245 c52e69 ef5990 ffafca ffdf82"),
    "white": palette("56604f a8b891 e9edd1 fffede efb947"),
    "lily": palette("78332a b44e20 eb791c ffae29 ffe272"),
    "red": palette("672434 a42131 da4031 f46942 fbb741"),
}
FALLEN = [
    palette(c) for c in ("7f4025 b55329 e68e28", "732c24 a13727 d4512c", "965638 c3792e e4aa39")
]


class Plants:
    """Use a small depth-tested layer in the same units as the single-ray plate."""

    def __init__(self, b):
        self.b = b
        p = self.p = b.plate
        self.rgb = np.zeros_like(b.lit)
        self.mask = np.zeros_like(p.live)
        self.major = self.mask.copy()
        self.warm = self.mask.copy()
        self.ground = p.is_kind("cliffs garden")
        self.trees = p.is_kind("pine maple ginkgo")
        self.space = self.ground | self.trees
        self.space |= p.is_kind("floor wall") & (p.pos[:, :, 2] < -0.035)
        self.crown_space = self.space | (p.group == "basket")
        self.crown_space |= p.is_kind("floor wall") & (p.rows > 380)
        self.allowed = self.space
        self.z = p.depth.copy()
        self.rng = Random(9531)
        self.depth = 0
        self.canopy = self.red = False

    def project(self, pos):
        self.depth = float((self.p.origin - pos) @ self.p.rotation[:, 2])
        return self.p.project(pos)

    def put(self, x, y, rgb):
        if not (0 <= x < rp.W and 0 <= y < rp.H and self.allowed[y, x]):
            return
        if self.z[y, x] < self.depth:
            return
        self.z[y, x] = self.depth
        self.rgb[y, x] = rgb
        self.mask[y, x] = True
        self.major[y, x] = self.canopy
        self.warm[y, x] = self.red

    def line(self, x, y, u, v, tone):
        n = max(abs(u - x), abs(v - y), 1)
        for i in range(n + 1):
            self.put(x + round((u - x) * i / n), y + round((v - y) * i / n), tone)

    def stamp(self, x, y, shape, ramp, shade=0, flip=False):
        for a, b, t in stencil(shape, flip):
            self.put(x + a, y + b, ramp[t + shade])

    def spray(self, x, y, radius, height, kind, light):
        rng = self.rng
        ramp = RAMPS[kind]
        steps = NEEDLES if kind == "pine" else FANS if kind == "ginkgo" else LEAVES
        # Overlap fans at their roots. A broken fringe above and below gives
        # the individual pads both a dark belly and an airy silhouette.
        for row in range(3):
            dy = [0, 0.51, -0.48][row]
            width = radius * (1 - abs(dy) * 0.34)
            count = max(2, round(width * 0.5))
            for i in range(count + 1):
                dx = (2 * i / count - 1) * width
                a = round(x + dx + rng.uniform(-1.45, 1.45))
                b = round(
                    y + dy * height + (dx / radius) ** 2 * height * 0.37 + rng.uniform(-1.6, 1.3)
                )
                v = (
                    light
                    + (row == 2)
                    - (row == 0)
                    - 0.5 * abs(dx / radius)
                    + rng.uniform(-0.73, 0.69)
                )
                shade = max(0, min(3, round(v)))
                self.stamp(a, b, rng.choice(steps), ramp, shade, rng.random() < 0.5)

    def pad(self, x, y, r, kind):
        rng = self.rng
        pine = kind == "pine"
        bush = kind in ("box", "jade")
        self.canopy = True
        self.red = kind in ("maple", "ginkgo")
        w = r * (0.86 if pine else 0.76 if kind == "maple" else 0.81)
        h = r * (0.29 if pine else 0.55 if kind == "maple" else 0.61)
        # Side shoots grow away from the central tuft. Avoid concentric rings
        # and leave some of the branch forks visible through the crown.
        if pine:
            shoots = [
                (-0.67, 0.28, 0.29),
                (0.67, 0.35, 0.28),
                (0.15, 0.04, 0.46),
                (-0.35, -0.18, 0.35),
                (0.43, -0.26, 0.26),
                (-0.08, -0.57, 0.31),
            ]
        else:
            shoots = [
                (-0.51, 0.39, 0.36),
                (0.47, 0.48, 0.42),
                (0.04, 0.05, 0.5),
                (-0.73, -0.04, 0.27),
                (0.68, -0.1, 0.28),
                (-0.19, 0.58, 0.31),
                (0.3, -0.43, 0.39),
                (-0.42, -0.47, 0.36),
                (-0.03, -0.72, 0.33),
            ]
        if r < 16:
            shoots = [(-0.49, 0.12, 0.38), (0.43, 0.15, 0.42), (-0.07, -0.33, 0.5)]
        for a, b, s in shoots:
            u = x + w * (a + rng.uniform(-0.1, 0.1))
            v = y + h * (b + rng.uniform(-0.22, 0.16))
            size = max(2.5, w * s * rng.uniform(0.84, 1.13))
            amount = 1.05 - 0.96 * b - 0.35 * a + rng.uniform(-0.54, 0.46)
            if bush:
                amount -= 0.38
            elif kind == "maple":
                amount += 0.24 if a < 0 else -0.13
            self.spray(u, v, size, max(2, size * (0.48 if pine else 0.9)), kind, amount)
        self.canopy = self.red = False

    def branches(self, crowns):
        p = self.p
        self.allowed = self.crown_space
        for kind, pos, width in crowns:
            x, y = self.project(pos)
            r = round(width * p.pitch)
            self.depth -= width * 0.58
            if x + r < -5 or x - r >= rp.W + 5 or y - r >= rp.H + 5:
                continue
            self.pad(x, y, r, kind)

    def shrubs(self):
        self.rng = Random(8813)
        self.allowed = self.space
        # Plant in groups on the shoulders of the slope, leaving the center
        # of the scree runs and the retaining courses open.
        for x, y, r in [
            (5, 47, 20),
            (83, 29, 21),
            (116, 19, 27),
            (152, 8, 18),
            (220, 44, 18),
            (206, 29, 11),
            (21, 92, 13),
            (503, 191, 13),
            (402, 174, 16),
            (442, 187, 11),
            (598, 162, 25),
            (633, 143, 15),
            (722, 95, 16),
            (778, 82, 25),
            (786, 22, 15),
            (782, 114, 12),
            (469, 280, 13),
            (498, 274, 12),
            (501, 290, 9),
            (44, 360, 21),
            (17, 369, 13),
            (9, 400, 26),
            (26, 419, 14),
            (61, 445, 17),
            (116, 351, 11),
            (214, 387, 13),
            (233, 400, 12),
            (244, 447, 26),
            (266, 431, 16),
            (305, 445, 11),
            (403, 443, 17),
            (423, 428, 19),
            (513, 433, 24),
            (532, 447, 15),
            (464, 402, 16),
            (270, 340, 10),
        ]:
            self.depth = self.p.depth[y, x] - 0.19
            self.pad(x, y - round(r * 0.43), r, self.rng.choice(("box", "jade", "box")))

    def lance(self, x, y, dx, dy, ramp, tone, wide):
        # A folded blade with a light upper rib and a darker lower plane.
        x2, y2 = x + dx, y + dy
        u, v = x + round(0.55 * dx), y + round(0.53 * dy - 0.23 * abs(dx))
        wx, wy = (0, 1) if abs(dx) > abs(dy) else (-1, 0)
        for k in range(-wide, wide + 1):
            c = ramp[max(0, min(6, tone + k))]
            self.line(x, y, u + k * wx, v + k * wy, c)
            self.line(u + k * wx, v + k * wy, x2, y2, c)
        self.line(x, y, u, v, ramp[max(1, tone - 1)])
        self.line(u, v, x2, y2, ramp[min(6, tone + 1)])

    def bamboo(self):
        rng = self.rng = Random(98029)
        p = self.p
        self.allowed = self.space | (p.is_kind("wall") & (p.pos[:, :, 2] < 0.45))
        for a, b, scale in [(8.93, 3.74, 0.75), (13.76, 11.31, 0.61), (4.91, 12.82, 0.64)]:
            for j in range(8):
                u = a + (j - 3.5) * 0.102 + rng.uniform(-0.055, 0.055)
                v = b - (j - 3.5) * 0.095 + rng.uniform(-0.045, 0.045)
                x, y = self.project((u, -v, -0.74))
                h = round(scale * rng.uniform(91, 151))
                lean = rng.uniform(-0.17, 0.17) * h
                segment = rng.randint(9, 14)
                tone = 1 + j % 3
                base = self.depth
                for i in range(h):
                    self.depth = base - i * 0.0115 - 0.098
                    node = i % segment
                    t = round(x + lean * (i / h) ** 1.45)
                    self.put(t - 1, y - i, REED[tone + 2 if node == 1 else tone])
                    self.put(t, y - i, REED[1 if node == 0 else tone + 2])
                    self.put(t + 1, y - i, REED[tone - 1])
                    if node == 0:
                        self.put(t - 2, y - i, REED[1])
                        if i > 0.22 * h:
                            sign = (-1) ** (i // segment + j)
                            dx = rng.randint(5, 13) * sign
                            dy = -rng.randint(4, 9)
                            self.line(t, y - i, t + dx, y - i + dy, REED[1])
                            self.line(t, y - i - 1, t + dx, y - i + dy - 1, REED[tone])
                            for k in range(5):
                                d = rng.randint(6, 13)
                                self.lance(
                                    t + dx,
                                    y - i + dy,
                                    sign * round((k - 1.4) * d * 0.48),
                                    round(d * (1.06 - 0.44 * k)),
                                    REED,
                                    rng.randint(2, 4),
                                    1 if k % 2 else 2,
                                )
                for k in range(-3, 4):
                    self.lance(
                        t,
                        y - h,
                        k * rng.randint(3, 5),
                        -rng.randint(6, 13) + abs(k) * 4,
                        REED,
                        rng.randint(1, 4),
                        1 if k % 2 else 2,
                    )

    def tuft(self, x, y, size, bright):
        rng = self.rng
        for i in range(rng.randint(6, 11)):
            dx = rng.randint(-size, size)
            dy = rng.randint(size // 2, size)
            a = x + dx // 3
            b = y + rng.randint(-1, 1)
            u, v = a + dx // 4, b - 2 * dy // 3
            self.line(a, b, u, v, GRASS[rng.randint(0, 2)])
            self.line(u, v, a + dx // 2, b - dy, GRASS[rng.randint(2, 4) + bright])

    def rosette(self, x, y, h):
        for k in [-3, 3, 0, 2, -1, 1, -2]:
            dx = round(h * k * 0.37)
            dy = round(-h * (1 - abs(k) * 0.23) * self.rng.uniform(0.73, 1.23))
            self.lance(x, y, dx, dy, HERB, self.rng.randint(1, 4), 2 if h > 9 else 1)

    def fern(self, x, y, h):
        for dx in (-h, h, -h // 2, h // 2, 0):
            dy = -h + abs(dx) // 2
            last = (x, y)
            for j in range(1, 7):
                u = x + round(dx * j / 6)
                v = y + round(dy * j / 6 - abs(dx) * 0.38 * sin(pi * j / 6))
                self.line(*last, u, v, HERB[2])
                last = (u, v)
                if j > 1:
                    s = min(3, 7 - j)
                    for sign in (-1, 1):
                        self.line(
                            u,
                            v,
                            u + s * sign,
                            v - 1 + sign * round(dx * 0.17),
                            HERB[(j + 2) // 2 + (sign < 0)],
                        )

    def gravel(self, x, y):
        shape = self.rng.choice(
            [("..33..", ".34423", "22221.", ".1100."), (".32.", "3221", ".110"), (".33", "211")]
        )
        self.stamp(x, y, shape, STONE, self.rng.randint(0, 1), self.rng.random() < 0.5)

    def ground_cover(self):
        p = self.p
        rng = self.rng = Random(128)
        self.allowed = self.space
        land = self.ground & (p.n[:, :, 2] > 0.44)
        # Jittered sites give each tuft a root on an actual lit face.
        for y0 in range(0, rp.H, 10):
            for x0 in range(0, rp.W, 11):
                x, y = x0 + rng.randrange(11), y0 + rng.randrange(10)
                if x >= rp.W or y >= rp.H or not land[y, x]:
                    continue
                self.depth = p.depth[y, x] - 0.075
                t = rng.random()
                if t < 0.086:
                    self.rosette(x, y, rng.randint(6, 13))
                elif t < 0.15:
                    self.fern(x, y, rng.randint(7, 12))
                elif t < 0.33:
                    for k in range(rng.randint(1, 4)):
                        self.gravel(x + rng.randint(-4, 4), y - rng.randint(0, 4))
                elif t < 0.72:
                    self.tuft(x, y, rng.randint(4, 10), int(p.ao[y, x] > 0.85))
                else:
                    self.stamp(x, y, rng.choice(LEAVES), HERB, 1)

    def flowers(self, x, y, name):
        rng = self.rng
        petal = BLOOM[name]
        self.rosette(x, y, 8)
        for i in range(3 if name == "lily" else 5):
            dx = (i - 1) * 5 if name == "lily" else (i - 2) * 3
            dy = -rng.randint(11, 17) if name == "lily" else -rng.randint(7, 13)
            u, v = x + dx, y + dy + abs(dx) // 2
            self.line(x, y, u, v, HERB[1])
            self.line(x, y - 1, u, v - 1, HERB[3])
            self.lance(x, y - 1, dx + rng.randint(-4, 4), dy // 2, HERB, 2, 1)
            if name == "lily":
                shape = ("...2...", "32.3.32", ".32332.", ".24322.", "..111..", "...0...")
            elif i % 3 == 0 or name == "pink":
                shape = ("..3..", ".3322", "23421", ".221.", ".10..")
            else:
                shape = (".32.", "3432", ".211", "..0.")
            self.stamp(u, v, shape, petal, 0, rng.random() < 0.5)

    def gardens(self):
        p = self.p
        rng = self.rng = Random(1968)
        # Short mats along the retaining stone and the damp feet of the wall.
        side = p.is_kind("wall floor") & (p.pos[:, :, 2] < -0.06)
        wet = side & (p.pos[:, :, 2] < -0.16)
        edge = np.zeros_like(wet)
        for step in range(1, 6):
            edge |= wet & px.shift(self.ground, (-step, 0))
        self.allowed = (self.space | side) & ~self.trees
        for y, x in zip(*np.where(edge)):
            if rng.random() < 0.055:
                self.depth = p.depth[y, x] - 0.09
                for k in range(4):
                    self.stamp(
                        x + rng.randint(-4, 4),
                        y - rng.randrange(3),
                        rng.choice(LEAVES),
                        HERB,
                        rng.choice([0, 1]),
                        k % 2,
                    )
                if rng.random() < 0.35:
                    self.tuft(x, y, 6, 0)

        # Low perennials at the foot of the fences, not across the walking lane.
        masonry = p.is_kind("wall floor") & ~p.is_mat("sand honey ochre wood nut oak")
        self.allowed = (self.space | masonry | p.plant) & ~self.trees & (self.b.mat == 0)
        for x, y in [
            (749, 201),
            (720, 216),
            (651, 238),
            (620, 263),
            (584, 277),
            (554, 292),
            (516, 307),
            (572, 402),
            (617, 435),
            (765, 424),
            (535, 397),
            (355, 192),
            (353, 91),
            (284, 73),
            (388, 220),
            (151, 332),
            (126, 325),
            (100, 316),
            (83, 307),
            (527, 209),
            (450, 261),
            (462, 430),
            (481, 435),
        ]:
            self.depth = p.depth[y, x] - 0.26
            for i in range(8):
                a = rng.randint(-9, 9)
                self.stamp(
                    x + a,
                    y - round(a * 0.32) - rng.randrange(3),
                    rng.choice(LEAVES),
                    HERB,
                    rng.randrange(3),
                    a < 0,
                )
            self.fern(x, y, 7 + x % 6)
            if x % 3:
                self.rosette(x + 5, y, 7 + y % 6)
            if y % 5:
                self.tuft(x - 5, y, 7, 1)

        for x, y, name in [
            (147, 333, "pink"),
            (246, 353, "white"),
            (59, 406, "lily"),
            (405, 206, "pink"),
            (474, 279, "lily"),
            (604, 215, "white"),
            (720, 216, "pink"),
            (586, 281, "white"),
            (559, 396, "red"),
            (542, 152, "red"),
            (454, 416, "pink"),
            (251, 53, "white"),
            (114, 319, "lily"),
            (268, 437, "red"),
            (288, 324, "lily"),
            (187, 359, "white"),
            (511, 189, "white"),
            (788, 105, "lily"),
            (617, 435, "white"),
        ]:
            self.depth = p.depth[y, x] - 0.39
            self.flowers(x, y, name)

    def litter(self):
        p = self.p
        rng = Random(4245)
        self.allowed = (
            p.is_kind("trail stairs_up stairs_down")
            | (p.is_kind("floor") & ~p.is_mat("sand honey ochre"))
        ) & (p.n[:, :, 2] > 0.82)
        self.allowed &= ~(self.b.lines[0] | self.b.lines[1] | self.b.lines[2])
        self.depth = 0
        # Group windfall in the lee of a step or curb.
        for x, y, count in [
            (234, 302, 6),
            (310, 265, 3),
            (433, 294, 7),
            (503, 328, 4),
            (592, 414, 6),
            (650, 430, 4),
            (687, 232, 4),
            (361, 136, 3),
            (97, 175, 3),
            (112, 192, 2),
            (574, 296, 4),
        ]:
            for i in range(count):
                u, v = x + rng.randint(-11, 11), y + rng.randint(-5, 5)
                coords = rng.choice(
                    [
                        [(0, 0), (1, 0), (2, -1), (1, -1), (2, 0), (3, -1)],
                        [(0, 0), (1, 0), (2, 1), (1, 1)],
                        [(0, 0), (0, -1), (1, 0), (2, 0), (1, 1)],
                    ]
                )
                for offset in (0, -1, 1, -2, 2, -3, 3):
                    if all(self.allowed[v + offset + b, u + a] for a, b in coords):
                        v += offset
                        break
                else:
                    continue
                ramp = FALLEN[rng.randrange(3)]
                for j, (a, b) in enumerate(coords):
                    self.put(u + a, v + b, ramp[0 if j == 0 else 2 if j == 1 else 1])

        stairs = p.is_kind("stairs_up stairs_down") & self.mask
        print("Stair leaf pixels", stairs.sum(), flush=True)
        assert stairs.any()

    def lotus(self):
        # The water and spray IDs keep their exact original footprint.
        p = self.p
        self.allowed = (p.group == "lotus") & ~self.b.lines[0]
        self.depth = 0
        pad = palette("0f5047 16835b 62a63d a4cf42 ccdc5a")
        for y, x in zip(*np.where(self.allowed)):
            i = 0 if y >= 299 or y == 293 else 2
            if y < 298 and x > 661:
                i = 3
            if x in (665, 671) and y in (297, 298):
                i = 4
            if (x == 668 and y >= 298) or (x == 664 and y == 298):
                i = 0
            self.put(x, y, pad[i])
        self.stamp(
            650,
            289,
            ("...3...", "3.323.3", "2334332", ".22422.", ".11111.", "..000.."),
            palette("852b56 d74674 ff89aa fffff0 ffce48"),
        )

    def finish(self):
        b, p = self.b, self.p
        outline, crease, rim, warm = b.lines
        cover = self.mask
        cover &= ~px.isolated(cover)
        crown = self.major & cover
        orphan = px.isolated(crown)
        cover[orphan] = False
        crown[orphan] = False
        # Close one-pixel holes without bridging open spaces between branches.
        holes = px.isolated(~crown) & self.crown_space & ~self.trees
        for layer in (self.rgb, self.z, self.warm):
            layer[holes] = px.shift(layer, (0, 1))[holes]
        cover[holes] = crown[holes] = True
        cover &= ~px.isolated(cover)
        assert not px.isolated(cover).any()
        edge = np.zeros_like(cover)
        warm_leaves = np.zeros_like(cover)
        for d in rp.CARDINAL:
            near = px.shift(crown, d)
            edge |= near & (px.shift(self.z, d) <= p.depth + 0.035)
            warm_leaves |= px.shift(self.warm, d)
        edge = px.thin(edge & ~crown & self.crown_space)
        outline[cover] = False
        warm[edge] = warm_leaves[edge]
        # Prefer removing the new leaf edge. Use the renderer's connectivity
        # test so thinning a junction cannot cut an existing stroke in two.
        ink = np.pad(outline | edge, 1)
        for y, x in zip(*np.where(px.blocks(ink))):
            if not ink[y : y + 2, x : x + 2].all():
                continue
            points = [(y, x), (y, x + 1), (y + 1, x), (y + 1, x + 1)]
            points.sort(key=lambda pt: outline[pt[0] - 1, pt[1] - 1])
            for i, j in points:
                if px.removable(ink, i, j):
                    ink[i, j] = False
                    break
            else:
                ink[y + 1, x + 1] = False
                ink[y + 1, x + 2] = True
        outline[:] = ink[1:-1, 1:-1]
        outline &= ~px.isolated(outline)
        crease[cover | outline] = False
        rim[cover | outline] = False
        assert not b.mat[cover | outline].any()
        p.plant |= cover
        for owner, (loc, flux) in b.lights.items():
            keep = ~(cover | outline)[loc]
            b.lights[owner] = (tuple(a[keep] for a in loc), flux[keep])
        b.base[cover] = self.rgb[cover]
        b.lit[cover] = self.rgb[cover]
        b.base = px.ink(b.base, b.lines)
        print("Vegetation, crowns", cover.sum(), crown.sum(), flush=True)


def paint(baked, crowns):
    plants = Plants(baked)
    plants.ground_cover()
    plants.shrubs()
    plants.bamboo()
    plants.gardens()
    plants.litter()
    plants.lotus()
    plants.rng = Random(9531)
    plants.branches(crowns)
    plants.finish()
