"""The cutaway, the crossing and the spring, in the original south-positive grid."""

from itertools import pairwise
from math import cos, pi, sin, tau
from random import Random

import numpy as np
from mathutils.bvhtree import BVHTree

import render_pixel as rp
import xian_build as old
from xian_build import at, blob, box, cyl, d, grid, hoop, lathe, pipe

rng = Random(714)
stone = ("slate", "slate2", "blue", "slate")
FLOW = 6.5
SPRING = (9.487, 1.739)


class Hillside(rp.Geometry):
    def __init__(self):
        super().__init__()
        self.groups = []
        self.lights = {}

    def mesh(self, mat, *args, **kwargs):
        n = len(self.tags)
        super().mesh(mat, *args, **kwargs)
        if len(self.tags) > n:
            self.groups.append(self.kind)

    def build(self):
        from xian2_land import landscape

        previous, d.mesh = d.mesh, self.mesh
        try:
            old.camera()
            cottage(self)
            furnishings(self)
            crossing(self)
            court(self)
            landscape(self)
        finally:
            d.mesh = previous
        print("Primitives and faces", len(self.tags), len(self.faces), flush=True)
        self.shadow = BVHTree.FromPolygons(self.vertices, self.solids)
        self.surface = BVHTree.FromPolygons(self.vertices, self.faces)


def tiles(g, length, h, run, rise, spacing=0.157, curl=0.08):
    """A shallow swept ridge with raised half-round caps and exposed rafter ends."""
    with g.assembly("roof"):
        count = round(length / spacing)
        for i in range(count):
            x = (i + 0.5) * length / count - length / 2
            z = h + curl * (2 * x / length) ** 6
            path = [(x, t * run, z + rise * (1 - abs(t)) ** 1.55) for t in (-1, -0.5, 0, 0.5, 1)]
            for a, b in pairwise(path):
                w = length / count / 2 + 0.004
                d.mesh(
                    "basalt", [(x + s, y, v) for _, y, v in (a, b) for s in (-w, w)], [(0, 1, 3, 2)]
                )
            pipe("deep", path, spacing * 0.32, n=8)
            blob("mortar", *path[0], spacing * 0.32, level=2)
            if i % 2 == 0:
                box("nut", x, -run + 0.13, z - 0.102, 0.073, 0.23, 0.10)
        for y, v in [(-run, 0), (0, rise + 0.032), (run, 0)]:
            path = [(t * length / 2, y, h + v + curl * t**6) for t in np.linspace(-1, 1, 23)]
            pipe("deep" if y else "mortar", path, spacing * 0.44)
            if y:
                pipe("wood", [(x, a, b - 0.066) for x, a, b in path], 0.051)
        for s in (-1, 1):
            pipe(
                "deep",
                [
                    (length / 2 * s, run * t, h + rise * (1 - abs(t)) ** 1.55 + curl)
                    for t in (-1, -0.5, 0, 0.5, 1)
                ],
                spacing * 0.46,
            )


def lattice(g, x, width, z=1.05, h=0.90):
    with g.assembly("window"), at(x, -0.043, z):
        box("pane", 0, 0, 0, width, 0.056, h)
        for side in (-1, 1):
            box("wood", side * width / 2, -0.03, 0, 0.067, 0.077, h)
            box("nut", 0, -0.044, h * side / 2, width + 0.14, 0.136, 0.071)
            box("wood", 0, -0.04, h * side * 0.31, width, 0.044, 0.043)
        n = round(width / 0.174)
        for i in range(1, n):
            box("wood", width * (i / n - 0.5), -0.045, 0, 0.032 if i % 3 else 0.06, 0.045, h)
        box("wood", 0, -0.04, 0, width, 0.041, 0.036)


def wall(g, length, posts, windows):
    with g.assembly("wall"):
        box("ivory", length / 2, 0.105, 0.91, length, 0.209, 1.82)
        for z, height, mat in [
            (0.11, 0.22, "wood"),
            (0.36, 0.27, "nut"),
            (0.51, 0.066, "wood"),
            (1.735, 0.16, "wood"),
        ]:
            box(mat, length / 2, 0.064, z, length, 0.219, height)
        for x in posts:
            box("wood", x, 0.047, 0.925, 0.15, 0.32, 1.85)
            box("slate", x, 0.047, 0.123, 0.208, 0.35, 0.246)
            box("nut", x, 0.047, 1.589, 0.233, 0.373, 0.115)
        for x, width in windows:
            lattice(g, x, width)


def fence(g, length, bays, height, timber=False):
    with g.assembly("wall"):
        post, top = ("wood", "oak") if timber else ("slate", "edge")
        box(post, length / 2, 0, 0.036, length, 0.164, 0.133)
        for i in range(bays + 1):
            x = length * i / bays
            box(post, x, 0, height * 0.5, 0.146, 0.163, height)
            box(top, x, 0, height, 0.185, 0.199, 0.058)
            if i < bays:
                span = length / bays
                box(
                    "nut" if timber else "mortar", x + span / 2, 0, height * 0.69, span, 0.091, 0.087
                )
                if height > 0.33:
                    for f in (0.25, 0.5, 0.75):
                        box("wood", x + span * f, 0, height * 0.38, 0.066, 0.067, height * 0.56)


def cottage(g):
    with g.assembly("floor"):
        box("rock", 2.46, -2.51, -0.715, 5.385, 5.416, 1.183)
        box("wood", 2.5, -2.53, -0.122, 5.325, 5.297, 0.188)
        for i in range(16):
            y = (i + 0.5) * 5 / 16
            a = 0
            while a < 5:
                b = min(5, a + rng.uniform(1.38, 2.71))
                if b > 4.48:
                    b = 5
                box(
                    rng.choice(("sand", "honey", "sand", "ochre")),
                    (a + b) / 2,
                    -y,
                    -0.039,
                    b - a,
                    5 / 16,
                    0.078,
                )
                a = b
    wall(g, 5.13, (0, 1.39, 3.03, 4.515, 5.06), ((0.703, 0.99), (3.74, 1.065)))
    with grid(0, 3.82, angle=pi / 2):
        wall(g, 3.82, (0.05, 0.78, 1.566, 3.358), ((1.193, 0.58), (2.486, 1.26)))
    with grid(2.54, -0.072):
        tiles(g, 5.79, 1.859, 0.525, 0.274)
    with grid(0, 5.086):
        fence(g, 5.099, 6, 0.235, True)
    with grid(5.081, 5.086, angle=pi / 2):
        fence(g, 1.47, 2, 0.29, True)
    with grid(5.098, 2.42, angle=pi / 2), g.assembly("wall"):
        box("ivory", 1.21, 0, 0.287, 2.42, 0.199, 0.574)
        box("deep", 1.21, 0, 0.591, 2.46, 0.265, 0.093)
        box("wood", 1.19, 0, 0.089, 2.44, 0.221, 0.178)
    with g.assembly("stairs_up"):
        for i in range(7):
            x, h = 1.034 - i * 0.234, (i + 1) * 0.117
            box("slate", x, -4.39, h / 2 - 0.125, 0.235, 1.071, h + 0.25)
            box("edge", x + 0.012, -4.39, h - 0.03, 0.25, 1.082, 0.064)
            for sign in (-1, 1):
                box("blue", x, -4.39 + sign * 0.542, h, 0.234, 0.11, 0.144)


def lantern(g, x, y, angle):
    with grid(x, y, 1.331, angle), g.assembly("lantern"):
        box("wood", 0, -0.158, 0.343, 0.078, 0.463, 0.065)
        with at(0, -0.326, 0):
            cyl("iron", 0, 0, 0.269, 0.019, 0.142)
            for s in (-1, 1):
                cyl("wood", 0, 0, s * 0.202, 0.121, 0.074)
                hoop("wine", 0, 0, s * 0.141, 0.16, 0.012)
            cyl("wine", 0, 0, -0.26, 0.016, 0.119)
            lathe("red", 0, 0, -0.445, [(0.043, 0), (0.022, 0.122), (0.041, 0.159)])
            with g.assembly("lightbox"):
                g.lights[g.owner] = (tuple(d.frame.translation), 0.779, 0.754)
                lathe(
                    "red",
                    0,
                    0,
                    0,
                    [
                        (0.102, -0.186),
                        (0.161, -0.138),
                        (0.194, -0.044),
                        (0.194, 0.044),
                        (0.161, 0.138),
                        (0.102, 0.186),
                    ],
                    16,
                )


def wick(g, x, y, z, h, radius, power):
    with at(x, y, z), g.assembly("flame"):
        center = d.frame.translation
        g.lights[g.owner] = ((center.x, center.y, center.z + h * 0.45), radius, power)
        d.flame(0, 0, 0, h)


def stove(g):
    with grid(0.46, 1.393, angle=pi / 4), g.assembly("stove"):
        box("slate", 0, 0, 0.068, 0.78, 0.679, 0.136)
        lathe("clay", 0, 0, 0.132, [(0.29, 0), (0.356, 0.105), (0.333, 0.418), (0.289, 0.46)])
        for z, r in [(0.172, 0.343), (0.551, 0.347)]:
            hoop("leather", 0, 0, z, r, 0.034)
        d.panel(
            "black",
            [
                (-0.185, 0.175),
                (0.185, 0.175),
                (0.185, 0.356),
                (0.11, 0.439),
                (0, 0.483),
                (-0.11, 0.439),
                (-0.185, 0.356),
            ],
            -0.343,
            0.039,
        )
        box("iron", 0, -0.37, 0.169, 0.43, 0.137, 0.051)
        for x, h in [(-0.092, 0.164), (0.069, 0.204), (-0.019, 0.259)]:
            wick(g, x, -0.385, 0.192, h, 0.667, 0.493)
        with g.assembly("pot"):
            lathe(
                "iron",
                0,
                0,
                0.58,
                [(0.148, 0), (0.238, 0.066), (0.25, 0.199), (0.177, 0.264), (0.188, 0.298)],
            )
            for s in (-1, 1):
                hoop("iron", s * 0.241, 0, 0.759, 0.087, 0.028, True, 0.64)
            cyl("mortar", 0, 0, 0.894, 0.205, 0.048)
            blob("nut", 0, 0, 0.941, 0.074, 0.074, 0.057, level=2)


def jar(g, x, y, z, mat, scale):
    with at(x, y, z, scale=scale), g.assembly("jar"):
        lathe(
            mat,
            0,
            0,
            0,
            [(0.079, 0), (0.108, 0.052), (0.108, 0.154), (0.062, 0.191), (0.075, 0.215)],
            12,
        )
        cyl("nut", 0, 0, 0.227, 0.078, 0.048, 12)
        box("paper", 0, -0.105, 0.112, 0.077, 0.014, 0.079)


def apothecary(g):
    with grid(2.212, 0.229), g.assembly("vault"):
        box("wood", 0, 0, 0.62, 1.422, 0.386, 1.24)
        for z in (0.105, 1.22):
            box("nut", 0, -0.017, z, 1.53, 0.487, 0.097)
        for row in range(5):
            for col in range(6):
                x, z = (col - 2.5) * 0.222, 0.26 + row * 0.201
                box("oak" if (col + 3 * row) % 5 else "nut", x, -0.211, z, 0.197, 0.049, 0.176)
                box("paper", x, -0.24, z + 0.031, 0.098, 0.019, 0.046)
                blob("iron", x, -0.251, z - 0.032, 0.034, level=2)
        for x, m, size in [
            (-0.515, "jade", 1.15),
            (-0.227, "ivory", 1),
            (0.198, "clay", 0.82),
            (0.46, "lime", 1.26),
        ]:
            jar(g, x, -0.092, 1.268, m, size)


def manual(g, x, y, z, s, angle):
    with at(x, y, z, angle, s), g.assembly("tome"):
        box("paper", 0, 0, 0.045, 0.414, 0.298, 0.066)
        for dz in (0.011, 0.084):
            box("book", 0, 0, dz, 0.433, 0.312, 0.022)
        box("ivory", 0.081, 0.046, 0.098, 0.149, 0.064, 0.012)
        for dy in (-0.105, 0, 0.105):
            box("lime", -0.162, dy, 0.099, 0.083, 0.019, 0.013)


def table(g):
    with grid(2.10, 1.80, 0.037, 0.117), g.assembly("desk"):
        for x in (-0.556, 0.556):
            for y in (-0.25, 0.25):
                box("wood", x, y, 0.273, 0.097, 0.102, 0.546)
            box("nut", x, 0, 0.158, 0.061, 0.551, 0.067)
        box("wood", 0, 0, 0.476, 1.231, 0.642, 0.119)
        box("oak", 0, 0, 0.563, 1.383, 0.761, 0.094)
        with g.assembly("mortar"), at(-0.38, -0.066, 0.613):
            lathe(
                "lime",
                0,
                0,
                0,
                [
                    (0.093, 0),
                    (0.124, 0.073),
                    (0.185, 0.166),
                    (0.185, 0.219),
                    (0.146, 0.219),
                    (0.118, 0.143),
                ],
            )
            cyl("fir", 0, 0, 0.158, 0.133, 0.026)
            pipe("lightwood", [(0, 0, 0.149), (-0.156, 0.041, 0.469)], [0.05, 0.032])
        old.herbs(-0.029, 0.156, 0.61, 0.641)
        manual(g, 0.348, -0.099, 0.612, 1.04, 0.15)


def stores(g):
    for x, y, scale in [(0.379, 3.35, 1.0), (0.927, 3.18, 0.875)]:
        with g.assembly("stores"), grid(x, y, scale=scale):
            lathe("oak", 0, 0, 0, [(0.205, 0), (0.262, 0.298), (0.229, 0.616)], 14)
            for k in range(14):
                with at(0, 0, 0, k * tau / 14):
                    pipe("nut", [(0, -0.211, 0), (0, -0.266, 0.298), (0, -0.23, 0.616)], 0.012)
            for z, r in [(0.078, 0.225), (0.431, 0.257), (0.562, 0.244)]:
                cyl("iron", 0, 0, z, r, 0.047)
            hoop("lightwood", 0, 0, 0.617, 0.214, 0.019)
    for x, y, s in [(0.493, 2.637, 1.05), (1.20, 2.465, 0.69)]:
        with g.assembly("basket"), grid(x, y, scale=s):
            lathe(
                "lightwood",
                0,
                0,
                0,
                [(0.159, 0), (0.279, 0.332), (0.239, 0.336), (0.197, 0.187)],
                12,
            )
            for j in range(5):
                hoop("oak", 0, 0, 0.068 * j + 0.056, 0.178 + j * 0.024, 0.016)
            old.herbs(0, 0, 0.276, 1.135)
            old.herbs(0.077, 0.044, 0.279, 0.758)
    with g.assembly("chest"), grid(3.55, 3.22, 0.045, 0.153):
        box("wood", 0, 0, 0.183, 0.834, 0.501, 0.366)
        box("nut", 0, 0, 0.408, 0.852, 0.516, 0.125)
        for x in (-0.325, 0.325):
            box("iron", x, 0, 0.24, 0.082, 0.533, 0.479)
            for z in (0.083, 0.392):
                blob("mortar", x, -0.274, z, 0.024)
        for z in (0.049, 0.329):
            box("iron", 0, 0, z, 0.857, 0.54, 0.047)
        box("lightwood", 0, -0.282, 0.303, 0.145, 0.047, 0.151)
        box("iron", 0, -0.315, 0.302, 0.047, 0.036, 0.073)
    with g.assembly("coins"), grid(3.55, 3.719, 0.048):
        for x, y, n in [
            (-0.22, 0.036, 2),
            (0.014, -0.094, 1),
            (0.179, 0.043, 3),
            (0.317, -0.081, 1),
        ]:
            cyl("silver", x, y, n * 0.019, 0.082, n * 0.036, 10)
            box("iron", x, y, n * 0.036 + 0.003, 0.038, 0.038, 0.011)


def furnishings(g):
    with g.assembly("runner"):
        box("wine", 2.75, -2.8, 0.02, 2.72, 2.79, 0.04)
    lantern(g, 0.087, 3.48, pi / 2)
    lantern(g, 4.498, 0.087, 0)
    apothecary(g)
    stove(g)
    table(g)
    stores(g)
    manual(g, 1.693, -4.381, 0.004, 0.985, 0.294)
    jar(g, 1.912, -3.165, 0.044, "clay", 1.05)
    jar(g, 2.56, -3.64, 0.044, "jade", 0.94)
    with g.assembly("basket"), grid(3.08, 4.467, 0.039, 0.33):
        cyl("oak", 0, 0, 0.027, 0.191, 0.059)
        hoop("lightwood", 0, 0, 0.059, 0.179, 0.021)
        old.herbs(0, 0, 0.069, 0.44)


def gate_leaf(g, w, h, closed):
    with g.assembly("door"):
        box("wood", 0, 0, h / 2, w, 0.075, h)
        for i in range(6):
            x = (i - 2.5) * w / 6
            box("nut" if i % 3 else "oak", x, -0.054, h / 2, w / 6 - 0.021, 0.047, h - 0.024)
        for z in (0.194, h - 0.219):
            box("wood", 0, -0.104, z, w, 0.061, 0.104)
            for side in (-1, 1):
                blob("iron", 0.398 * w * side, -0.142, z, 0.026)
        x = (-0.31 if closed else 0.31) * w
        box("iron", x, -0.082, 0.648, 0.126, 0.061, 0.122)
        hoop("mortar", x, -0.152, 0.586, 0.074, 0.024, True)
        if closed:
            box("iron", -0.306, -0.125, 0.412, 0.541, 0.062, 0.052)
            with at(0.044, -0.102, 0.643, roll=0.738):
                box("wood", 0, 0, 0, 0.094, 0.052, 1.186)


def crown(x):
    return 0.171 * (1 - ((x - FLOW) / 1.5) ** 2)


def bridge(g):
    with g.assembly("floor"):
        for a, b in pairwise(np.linspace(5, 8, 10)):
            for y in (2.2, 3.2):
                d.panel(
                    rng.choice(("edge", "paver", "paver", "lime")),
                    [(a, crown(a) - 0.117), (b, crown(b) - 0.117), (b, crown(b)), (a, crown(a))],
                    -y - 0.5,
                    1,
                )
    with g.assembly("arch"):

        def arc(t, r):
            return (FLOW + 1.273 * r * sin(t), -1.051 + 0.951 * r * cos(t))

        for a, b in pairwise(np.linspace(-pi / 2, pi / 2, 16)):
            left, right = arc(a, 1), arc(b, 1)
            d.panel(
                "rock",
                [
                    left,
                    right,
                    (right[0], crown(right[0]) - 0.095),
                    (left[0], crown(left[0]) - 0.095),
                ],
                -3.203,
                2.163,
            )
            d.panel(
                rng.choice(("lime", "edge", "slate2")),
                [left, right, arc(b, 1.229), arc(a, 1.229)],
                -4.296,
                0.106,
            )
        for x in (5.125, 7.875):
            box("rock", x, -3.236, -0.612, 0.258, 2.219, 1.118)
    with g.assembly("wall"):
        for a, b in pairwise(np.linspace(5, 8, 4)):
            d.panel(
                "slate",
                [
                    (a, crown(a) - 0.106),
                    (b, crown(b) - 0.106),
                    (b, crown(b) + 0.085),
                    (a, crown(a) + 0.085),
                ],
                -4.329,
                0.183,
            )
            pipe("nut", [(x, -4.349, crown(x) + 0.218) for x in (a, b)], 0.048)
            for f in (0.25, 0.5, 0.75):
                x = a + f * (b - a)
                box("wood", x, -4.349, crown(x) + 0.132, 0.045, 0.06, 0.167)
        for x in np.linspace(5, 8, 4):
            z = crown(x)
            box("edge", x, -4.345, z + 0.137, 0.14, 0.163, 0.318)
            box("lime", x, -4.345, z + 0.311, 0.187, 0.186, 0.075)
            blob("blue", x, -4.345, z + 0.371, 0.054, level=2)


def crossing(g):
    bridge(g)
    with grid(5.12, 3, angle=pi / 2), g.assembly("gate"):
        for x in (-0.606, 0.606):
            box("wood", x, 0, 0.773, 0.159, 0.222, 1.546)
            box("slate", x, 0, 0.139, 0.242, 0.275, 0.278)
            box("nut", x, 0, 1.29, 0.243, 0.31, 0.113)
        box("nut", 0, 0, 1.456, 1.638, 0.269, 0.151)
        box("oak", 0, 0, 0.043, 1.204, 0.247, 0.089)
        tiles(g, 1.676, 1.609, 0.283, 0.115, 0.139, 0.035)
    with grid(5.749, 2.557, 0.051, -0.253):
        gate_leaf(g, 1.015, 1.289, False)
    with grid(7.18, 2.21, 0.122), g.assembly("wall"):
        box("ivory", -1.253, 0.121, 0.462, 1.507, 0.242, 1.021)
        box("deep", -1.253, 0.121, 0.994, 1.523, 0.326, 0.107)
        for x in (-0.56, 0.56):
            box("wood", x, 0, 0.679, 0.144, 0.233, 1.388)
            box("slate", x, 0, 0.122, 0.193, 0.284, 0.26)
        box("wood", 0, 0, 1.39, 1.357, 0.272, 0.123)
        gate_leaf(g, 0.999, 1.329, True)
        tiles(g, 1.536, 1.483, 0.245, 0.106, 0.147, 0.031)
    with grid(*d.TRAP, crown(d.TRAP[0]) + 0.055, roll=0.076), g.assembly("flagstone"):
        box("mortar", 0, 0, -0.019, 0.797, 0.781, 0.059)
        d.prism(
            "edge",
            [
                (-0.379, -0.368),
                (0.303, -0.368),
                (0.377, -0.265),
                (0.377, 0.364),
                (-0.317, 0.364),
                (-0.379, 0.288),
            ],
            0.008,
            0.047,
        )
        for pts in [
            [
                (-0.37, 0.147),
                (-0.164, 0.026),
                (-0.067, 0.127),
                (0.072, -0.113),
                (0.191, -0.073),
                (0.299, -0.367),
            ],
            [(0.072, -0.113), (0.131, 0.136), (0.37, 0.273)],
        ]:
            pipe("basalt", [(x, y, 0.049) for x, y in pts], 0.021, n=5)
    with grid(5.94, 3.56, crown(5.94) + 0.059, 0.277, roll=-0.076), g.assembly("dagger"):
        d.prism(
            "silver",
            [(-0.174, -0.062), (0.226, -0.066), (0.436, 0), (0.226, 0.062), (-0.174, 0.061)],
            0,
            0.035,
        )
        pipe("slate", [(-0.171, 0, 0.038), (0.368, 0, 0.038)], 0.013)
        box("iron", -0.192, 0, 0.048, 0.062, 0.321, 0.076)
        box("wood", -0.324, 0, 0.041, 0.22, 0.101, 0.079)
        blob("iron", -0.454, 0, 0.046, 0.069, level=2)


def shrine(g):
    with grid(10.737, 0.897), g.assembly("altar"):
        for m, z, w, depth, h in [
            ("slate", 0.061, 1.325, 0.954, 0.122),
            ("edge", 0.167, 1.172, 0.831, 0.096),
            ("rock", 0.329, 0.959, 0.699, 0.235),
            ("edge", 0.498, 1.166, 0.88, 0.111),
        ]:
            box(m, 0, 0, z, w, depth, h)
        box("wood", 0, 0.234, 0.917, 0.906, 0.153, 0.837)
        box("wine", 0, 0.113, 0.907, 0.535, 0.07, 0.656)
        for x in (-0.414, 0.414):
            box("nut", x, 0.023, 0.929, 0.095, 0.41, 0.779)
            box("wood", x, -0.089, 1.269, 0.18, 0.301, 0.116)
        tiles(g, 1.388, 1.368, 0.468, 0.209, 0.124, 0.087)
        with g.assembly("effigy"), at(0, -0.012, 0.551):
            lathe("slate", 0, 0, 0, [(0.195, 0), (0.212, 0.096), (0.141, 0.259), (0.079, 0.299)], 12)
            blob("lime", 0, -0.031, 0.388, 0.117, 0.115, 0.131, level=2)
            blob("ivory", 0, -0.119, 0.284, 0.08, 0.067, 0.119, level=2)
            cyl("deep", 0, 0, 0.502, 0.145, 0.078, 12)
            box("mortar", 0, 0, 0.559, 0.213, 0.156, 0.076)
        with g.assembly("incense"), at(0, -0.371, 0.557):
            lathe("iron", 0, 0, 0, [(0.082, 0), (0.076, 0.054), (0.144, 0.124), (0.135, 0.167)], 14)
            cyl("slate", 0, 0, 0.169, 0.107, 0.015)
            for i in (-1, 0, 1):
                pipe("leather", [(i * 0.04, 0, 0.175), (i * 0.064, 0, 0.397)], 0.012)
        for x in (-0.407, 0.407):
            with g.assembly("candles"):
                cyl("iron", x, -0.338, 0.591, 0.092, 0.08)
                cyl("red", x, -0.338, 0.759, 0.052, 0.277)
                wick(g, x, -0.338, 0.896, 0.162, 0.616, 0.853)


def descent(g):
    with grid(*d.STAIRS), g.assembly("stairs_down"):
        box("black", 0, 0, -0.636, 1.361, 1.117, 0.08)
        for i in range(6):
            x = -0.564 + i * 0.192
            z = -0.01 - i * 0.096
            box("slate", x, 0, z - 0.118, 0.193, 1.089, 0.236)
            box("edge", x + 0.069, 0, z - 0.011, 0.052, 1.069, 0.027)
        for side in (-1, 1):
            box("rock", 0, side * 0.57, -0.271, 1.4, 0.084, 0.634)
            for x in (-0.489, -0.149, 0.191, 0.531):
                box("blue", x, side * 0.566, 0.048, 0.328, 0.113, 0.096)
        with g.assembly("cave"), at(0.089, -0.035, -0.144):
            box("black", 0.556, 0, -0.196, 0.098, 1.105, 0.721)
            d.panel(
                "black",
                [
                    (-0.18, -0.434),
                    (0.825, -0.434),
                    (0.825, 0.411),
                    (0.551, 0.657),
                    (0.187, 0.628),
                    (-0.18, 0.292),
                ],
                0.483,
                0.207,
            )
            for x, y, h, r in [
                (-0.224, 0.511, 0.243, 0.211),
                (-0.112, 0.502, 0.456, 0.177),
                (0.123, 0.495, 0.633, 0.204),
                (0.439, 0.504, 0.709, 0.265),
                (0.727, 0.424, 0.538, 0.223),
                (0.752, 0.341, 0.244, 0.231),
                (0.728, -0.116, 0.102, 0.139),
                (0.712, -0.441, 0.041, 0.125),
            ]:
                blob("rock", x, y, h, r, 0.204, r, 0.201, 1)
            rp.moss(0.411, 0.471, 0.837, 0.236, 0.155, 0.071)


def court(g):
    hole = d.aperture(*d.STAIRS, 1.32, 1.08)
    with g.assembly("floor"):
        for a, b, c, e in d.pieces(7.77, 11.71, -0.208, 4.421, hole):
            box("rock", (a + b) / 2, -(c + e) / 2, -0.769, b - a, e - c, 1.456)
        for x in (8, 9, 10, 11):
            for y in (0, 1, 2, 3, 4):
                for a, b, c, e in d.pieces(x, min(11.5, x + 1), y, min(4.2, y + 1), hole):
                    if b > a and e > c:
                        box(
                            rng.choice(stone), (a + b) / 2, -(c + e) / 2, -0.041, b - a, e - c, 0.082
                        )
    with grid(8, 2.21, angle=pi / 2), g.assembly("wall"):
        box("rock", 1.105, 0.081, 0.364, 2.21, 0.26, 0.895)
        box("slate", 1.105, 0.081, 0.844, 2.21, 0.346, 0.101)
    with grid(8.02, 4.29):
        fence(g, 3.57, 4, 0.224)
    with grid(11.59, 4.29, angle=pi / 2):
        fence(g, 4.36, 5, 0.235)
    shrine(g)
    descent(g)
    with grid(8.535, 3.514), g.assembly("boulder"):
        blob("mortar", 0, 0, 0.269, 0.438, 0.379, 0.41, 0.184, 2)
        rp.moss(-0.024, 0.035, 0.59, 0.31, 0.282, 0.132)
        rp.drape(-0.084, -0.218, 0.56, 0.241, 0.136)
        rp.ferns(0.311, 0.108, 0.089, 0.413)
