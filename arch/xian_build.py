"""Sky terraces. Positions are in the original south-positive dungeon grid."""

from itertools import pairwise
from math import cos, pi, sin, tau
from random import Random

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import render_pixel as rp

d = rp.d
at, grid, box, cyl = d.at, d.grid, d.box, d.cyl
pipe, hoop, blob, lathe = d.pipe, d.hoop, d.blob, d.lathe
rng = Random(281)
pick, jitter = rng.choice, rng.uniform


def camera():
    # Frozen from render_pixel.Geometry.build(), before adding the mountain skirts.
    cam = bpy.data.cameras.new("Dimetric")
    cam.type = "ORTHO"
    cam.ortho_scale = 16.778398513793945
    ob = bpy.data.objects.new(cam.name, cam)
    d.scene.collection.objects.link(ob)
    d.scene.camera = ob
    ob.location = (20.94359588623047, -17.69359588623047, 13.175518035888672)
    ob.rotation_euler = (pi / 3, 0, pi / 4)
    back = ob.location - (ob.rotation_euler.to_matrix() @ Vector((0, 0, 38)))
    with at(*back, angle=pi / 4, tilt=pi / 3):
        box("cliff", 0, 0, 0, 21, 13, 0.02)


class Terraces(rp.Geometry):
    def build(self):
        # Route the seeded builders through the same primitive ID collector as v2.
        previous = d.mesh
        d.mesh = self.mesh
        try:
            camera()
            foundations(self)
            architecture(self)
            alchemy(self)
            bridge(self)
            spring(self)
            garden(self)
        finally:
            d.mesh = previous
        self.shadow = BVHTree.FromPolygons(self.vertices, self.solids)
        self.surface = BVHTree.FromPolygons(self.vertices, self.faces)


def crag(x, y, radius, height, dx, dy):
    n = 7
    phase = jitter(0, 1)
    rays = [(cos(phase + i * tau / n), sin(phase + i * tau / n)) for i in range(n)]
    profile = [(0, 0.69), (0.21, 1), (0.57, 0.84), (0.81, 0.63), (1, 0.26)]
    points = []
    for t, w in profile:
        for u, v in rays:
            r = radius * w * jitter(0.78, 1.15)
            points.append(
                (x + u * r + dx * t, y + v * r + dy * t, -0.23 - height * t + jitter(-0.09, 0.09))
            )
    faces = d.ring_faces(n, len(profile))
    d.mesh(
        pick(["rock", "deep", "basalt", "deep", "mortar"]),
        points,
        faces + [tuple(range(n)), tuple(range(len(points) - n, len(points)))],
    )


def foundations(g):
    with g.assembly("floor"):
        for x0, x1, y0, y1, colors in [
            (0, 5, 0, 5, ["sand", "paver", "honey", "sand"]),
            (5, 8, 2.2, 4.2, ["slate", "slate2", "slate"]),
            (8, 11.5, 0, 4.2, ["blue", "edge", "blue", "slate2"]),
        ]:
            for x in np.arange(x0, x1):
                for y in np.arange(y0, y1):
                    w, h = min(1, x1 - x), min(1, y1 - y)
                    box(pick(colors), x + w / 2, -y - h / 2, -0.06, w, h, 0.12)

    for x0, x1, y0, y1 in [(-0.28, 5.28, -0.28, 5.28), (7.72, 11.78, -0.28, 4.48)]:
        w, h = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, -(y0 + y1) / 2
        with g.assembly("bluff"):
            for a in np.arange(x0 + 0.18, x1, 0.43):
                for b in np.arange(y0 + 0.18, y1, 0.44):
                    if min(a - x0, x1 - a, b - y0, y1 - b) > 0.72:
                        continue
                    crag(
                        a,
                        -b,
                        jitter(0.28, 0.49),
                        jitter(1.38, 3.0),
                        (cx - a) * jitter(0.08, 0.36),
                        (cy + b) * jitter(0.08, 0.35),
                    )
            box("basalt", cx, cy, -1.38, w - 1.1, h - 1.1, 2.4)
        with g.assembly("plinth"):
            for mat, z, deep, extra in [
                ("jade", -0.345, 0.21, -0.13),
                ("brass", -0.24, 0.05, -0.035),
                ("patina", -0.176, 0.10, -0.02),
                ("lime", -0.087, 0.108, 0.04),
            ]:
                box(mat, cx, cy, z, w + extra, h + extra, deep)

    with g.assembly("plinth"):
        box("slate2", 6.5, -3.2, -0.10, 2.46, 2.56, 0.14)
        for y in (-4.32, -2.08):
            curve = [
                (5.28 + 2.44 * t, -0.30 - 0.72 * (2 * t - 1) ** 2) for t in np.linspace(0, 1, 23)
            ]
            d.panel("slate", [(5.28, -0.14), (7.72, -0.14)] + curve[::-1], y, 0.30)
            for mat, r, dz in [("jade", 0.085, 0), ("ivory", 0.045, 0.041)]:
                pipe(mat, [(x, y - 0.156, z + dz) for x, z in curve], r)
            box("patina", 6.50, y, -0.184, 2.48, 0.33, 0.08)
            box("gold", 6.5, y, -0.215, 2.50, 0.342, 0.025)
    with g.assembly("stairs_up"):
        for i in range(9):
            x, h = 0.99 - 0.22 * i, 0.135 * (i + 1)
            box("slate", x, -4.39, h - 0.12, 0.223, 1.05, 0.24)
            box("lime", x + 0.01, -4.39, h - 0.025, 0.246, 1.08, 0.055)
            for side in (-1, 1):
                box("patina", x, -4.39 + side * 0.52, h, 0.22, 0.071, 0.064)
                if i in (0, 4, 8):
                    post(x, -4.39 + side * 0.52, h, 0.31)
    # Small banks of mist lap against the upper treads.
    with g.assembly("vapor"):
        for i in range(15):
            blob(
                "sky",
                jitter(-1.34, -0.70),
                -4.4 + jitter(-0.78, 0.78),
                jitter(1.03, 1.25),
                jitter(0.21, 0.47),
                jitter(0.22, 0.49),
                jitter(0.13, 0.27),
                level=2,
            )


def post(x, y, z, h):
    with at(x, y, z):
        box("lime", 0, 0, h * 0.44, 0.115, 0.115, 0.88 * h)
        box("edge", 0, 0, 0.044, 0.174, 0.174, 0.088)
        box("patina", 0, 0, h - 0.085, 0.151, 0.151, 0.052)
        box("ivory", 0, 0, h - 0.039, 0.183, 0.183, 0.061)
        lathe("lime", 0, 0, h - 0.01, [(0.083, 0), (0.067, 0.056), (0.015, 0.107)], 8)


def railing(g, x, y, angle, length, bays, h):
    with grid(x, y, angle=angle), g.assembly("rail"):
        step = length / bays
        for i in range(bays + 1):
            post(i * step, 0, 0, h + 0.09)
        box("lime", length / 2, 0, 0.02, length, 0.248, 0.096)
        box("lime", length / 2, 0, h - 0.048, length, 0.119, 0.082)
        box("ivory", length / 2, 0, h - 0.008, length, 0.136, 0.035)
        for i in range(bays):
            cx = (i + 0.5) * step
            for sign in (-1, 1):
                box("edge", cx + sign * step * 0.31, 0, h / 2, 0.065, 0.068, h - 0.09)
            if h > 0.29:
                pipe(
                    "lime",
                    [
                        (cx + step * 0.215 * u, 0, h * 0.46 + (h * 0.36 - 0.035) * v)
                        for u, v in ((1, 0), (0, 1), (-1, 0), (0, -1))
                    ],
                    0.034,
                    True,
                )


def roof(g, length, height, width, up_left=True, up_right=True):
    # A swept tile field. The end ribs rise most near the drip edge.
    with g.assembly("roof"):

        def surface(u, v):
            end = max(-u if up_left else 0, u if up_right else 0, 0)
            curl = end**5 * (0.12 + 0.27 * abs(v) ** 2)
            return (
                length * 0.5 + u * (length * 0.5 + 0.34 + 0.16 * abs(v)),
                0.1 + v * width,
                height + 0.41 * (1 - abs(v)) ** 1.82 + curl,
            )

        count = round((length + 0.85) / 0.155)
        us = np.linspace(-1, 1, count + 1)
        vs = np.linspace(-1, 1, 11)
        for i, (a, b) in enumerate(pairwise(us)):
            verts = [surface(u, v) for v in vs for u in (a, b)]
            d.mesh(
                "jade" if i % 4 else "patina",
                verts,
                [(j, j + 1, j + 3, j + 2) for j in range(0, 20, 2)],
            )
            pipe("book", [surface(a, v) for v in vs], 0.039)
            x, y, z = surface(a, -1)
            blob("brass", x, y - 0.014, z, 0.032, level=2)
        for v in (-1, 1, 0):
            path = [surface(u, v) for u in us]
            pipe("book", path, 0.067 if v else 0.093)
            pipe("gold", [(x, y - 0.048, z + 0.031) for x, y, z in path], 0.024)
            if v:
                pipe("red", [(x, y, z - 0.085) for x, y, z in path], 0.057)
            for end, up in ((-1, up_left), (1, up_right)):
                if not up:
                    continue
                x, y, z = surface(end, v)
                pipe(
                    "brass",
                    [(x + end * t * 0.21, y, z + 0.31 * t * t) for t in np.linspace(0, 1, 8)],
                    np.linspace(0.078, 0.006, 8).tolist(),
                )
        for u in (-1, 1):
            pipe("jade", [surface(u, v) for v in vs], 0.076)
            pipe("gold", [(x, y, z + 0.058) for x, y, z in (surface(u, v) for v in vs)], 0.021)


def pavilion(g, x, y, angle, length, height, bays, *, sun=False, up_left=True, up_right=True):
    with grid(x, y, angle=angle):
        step = length / bays
        with g.assembly("wall"):
            box("jade", length / 2, 0.103, 0.128, length, 0.226, 0.256)
            box("gold", length / 2, 0, 0.226, length, 0.085, 0.046)
            for i in range(bays):
                cx = (i + 0.5) * step
                panel = "pane" if sun and i == 1 else "paper"
                box(panel, cx, 0.119, height * 0.5, step, 0.09, height - 0.1)
                box("wood", cx, 0.039, 0.416, step, 0.08, 0.35)
                box("nut", cx, -0.009, 0.405, step - 0.226, 0.045, 0.255)
                for z in (0.59, height - 0.335):
                    box("wood", cx, 0.026, z, step, 0.102, 0.073)
                    box("brass", cx, -0.027, z + 0.026, step, 0.031, 0.022)
                for j in (-2, -1, 1, 2):
                    if panel == "pane" and abs(j) == 1:
                        continue
                    box(
                        "wood",
                        cx + j * step / 6,
                        0.035,
                        (height + 0.24) / 2,
                        0.044,
                        0.046,
                        height - 0.92,
                    )
                for z in (0.755, height - 0.485):
                    box("wood", cx, 0.027, z, step, 0.041, 0.038)
                if panel != "pane":
                    for j in (-1, 0, 1):
                        pipe(
                            "nut",
                            [
                                (
                                    cx + j * step / 3 + step / 6 * u,
                                    0,
                                    (height + 0.24) / 2 + 0.207 * v,
                                )
                                for u, v in ((1, 0), (0, 1), (-1, 0), (0, -1))
                            ],
                            0.021,
                            True,
                        )
            for mat, dz, w, h in [
                ("wood", 0.196, 0.285, 0.20),
                ("red", 0.129, 0.328, 0.108),
                ("gold", 0.051, 0.38, 0.051),
                ("book", -0.014, 0.428, 0.077),
            ]:
                box(mat, length / 2, 0.08, height - dz, length + 0.33, w, h)
        for i in range(bays + 1):
            with at(i * step, 0, 0), g.assembly("column"):
                cyl("red", 0, 0, height / 2, 0.093, height, 12)
                for z, r, h, m in [
                    (0.131, 0.146, 0.26, "lime"),
                    (0.278, 0.137, 0.065, "brass"),
                    (height - 0.424, 0.113, 0.047, "gold"),
                    (height - 0.338, 0.138, 0.084, "nut"),
                ]:
                    cyl(m, 0, 0, z, r, h, 12)
                for j in range(3):
                    box(
                        ("brass", "jade", "red")[j],
                        0,
                        -0.026,
                        height - 0.26 + j * 0.086,
                        0.29 + 0.194 * j,
                        0.31 + j * 0.107,
                        0.093,
                    )
        roof(g, length, height, 0.5, up_left, up_right)


def architecture(g):
    pavilion(g, 0, 3.83, pi / 2, 3.83, 1.83, 3, up_right=False)
    pavilion(g, 0, 0, 0, 5.10, 1.83, 4, up_left=False)
    pavilion(g, 8, 2.2, pi / 2, 2.2, 1.88, 2, up_right=False)
    pavilion(g, 8, 0, 0, 3.53, 1.88, 3, sun=True, up_left=False)
    for params in [
        (-0.13, 5.13, 0, 5.26, 5, 0.27),
        (5.13, 5.13, pi / 2, 1.40, 2, 0.27),
        (5.13, 2.27, pi / 2, 2.27, 2, 0.39),
        (5.18, 4.32, 0, 2.72, 3, 0.24),
        (5.2, 2.08, 0, 1.37, 2, 0.47),
        (7.90, 4.32, 0, 3.75, 4, 0.28),
        (11.65, 4.32, pi / 2, 4.38, 4, 0.32),
    ]:
        railing(g, *params)


def fire(g, x, y, z, h):
    with g.assembly("flame"):
        d.flame(x, y, z, h)


def lantern(g, x, y, angle):
    with grid(x, y, 1.375, angle), g.assembly("lantern"):
        pipe("wood", [(0, 0, 0.282), (0, -0.366, 0.282)], 0.032)
        with at(0, -0.30, 0, pi / 4 - angle):
            lathe(
                "red",
                0,
                0,
                0,
                [(0.096, -0.195), (0.178, -0.132), (0.2, 0.0), (0.178, 0.133), (0.098, 0.195)],
                16,
            )
            for sign in (-1, 1):
                cyl("brass", 0, 0, sign * 0.197, 0.118, 0.062)
                hoop("gold", 0, 0, sign * 0.152, 0.153, 0.016)
            blob("amber", 0, -0.16, 0, 0.142, 0.06, 0.165, level=2)
            fire(g, 0, -0.216, -0.108, 0.242)
            cyl("gold", 0, 0, -0.257, 0.027, 0.102)
            lathe(
                "velvet", 0, 0, -0.46, [(0.048, 0), (0.027, 0.137), (0.048, 0.172), (0.016, 0.197)]
            )


def furnace(g):
    with grid(0.431, 1.393, angle=pi / 4), g.assembly("furnace"):
        cyl("jade", 0, 0, 0.055, 0.472, 0.11, 8)
        cyl("brass", 0, 0, 0.12, 0.441, 0.04, 8)
        for i in range(3):
            with at(0, 0, 0, tau * i / 3 + pi / 3):
                pipe(
                    "bronze",
                    [(0, -0.314, 0.141), (0, -0.226, 0.33), (0, -0.31, 0.506)],
                    [0.066, 0.047, 0.083],
                )
                blob("gold", 0, -0.313, 0.175, 0.063, level=2)
        lathe(
            "bronze",
            0,
            0,
            0,
            [
                (0.129, 0.308),
                (0.306, 0.373),
                (0.378, 0.514),
                (0.371, 0.631),
                (0.278, 0.744),
                (0.308, 0.817),
                (0.221, 0.822),
                (0.182, 0.632),
            ],
        )
        for r, h in ((0.28, 0.37), (0.38, 0.582), (0.324, 0.70), (0.315, 0.811)):
            hoop("gold", 0, 0, h, r, 0.023)
        for s in (-1, 1):
            pipe(
                "brass",
                [
                    (s * x, 0, h)
                    for x, h in [
                        (0.356, 0.55),
                        (0.495, 0.624),
                        (0.53, 0.805),
                        (0.407, 0.825),
                        (0.374, 0.76),
                    ]
                ],
                0.04,
            )
        for i in range(8):
            with at(0, 0, 0, tau * i / 8):
                hoop("brass", 0, -0.375, 0.508, 0.068, 0.016, True)
                blob("velvet", 0, -0.379, 0.508, 0.055, 0.024, 0.057, level=2)
                fire(g, 0, -0.404, 0.464, 0.109)
        cyl("ember", 0, 0, 0.788, 0.242, 0.046)
        for i in range(7):
            a = tau * i / 7
            fire(g, 0.169 * cos(a), 0.15 * sin(a), 0.79, jitter(0.24, 0.47))
        fire(g, 0, 0, 0.791, 0.666)


def gourd(x, y, z, s, m):
    with at(x, y, z, scale=s):
        lathe(
            m,
            0,
            0,
            0,
            [
                (0.1, 0),
                (0.17, 0.079),
                (0.16, 0.164),
                (0.074, 0.237),
                (0.116, 0.32),
                (0.109, 0.394),
                (0.045, 0.445),
                (0.044, 0.508),
            ],
            16,
        )
        cyl("gold", 0, 0, 0.499, 0.056, 0.046)
        cyl("red", 0, 0, 0.244, 0.089, 0.042)
        blob("ivory", 0.046, -0.152, 0.146, 0.037)


def scroll(x, y, z, s, angle):
    with at(x, y, z, angle, s, roll=pi / 2):
        cyl("paper", 0, 0, 0, 0.091, 0.64)
        cyl("wood", 0, 0, 0, 0.037, 0.715)
        for dz in (-0.292, 0, 0.292):
            cyl("red" if not dz else "brass", 0, 0, dz, 0.099, 0.055)


def herbs(x, y, z, size):
    with at(x, y, z, scale=size):
        for i in range(10):
            with at(0, 0, 0, i * 2.4):
                h = jitter(0.19, 0.41)
                d.ribbon(
                    pick(["fern", "leaf", "moss"]),
                    [(0, 0, 0), (0, 0.11, h * 0.65), (0, 0.26, h)],
                    [0.02, 0.073, 0.006],
                    (1, 0, 0),
                    (0, -0.2, 0.26),
                    "Foliage",
                )


def desk(g):
    with grid(2.10, 1.80, 0.034, 0.14), g.assembly("desk"):
        for x in (-0.518, 0.518):
            for y in (-0.232, 0.232):
                box("wine", x, y, 0.168, 0.095, 0.096, 0.336)
                box("brass", x, y, 0.047, 0.122, 0.116, 0.082)
        box("velvet", 0, 0, 0.279, 1.16, 0.564, 0.131)
        box("brass", 0, 0, 0.35, 1.317, 0.668, 0.048)
        box("wood", 0, 0, 0.411, 1.374, 0.701, 0.084)
        with g.assembly("writing"):
            box("paper", -0.054, -0.081, 0.463, 0.635, 0.408, 0.02)
            for x in (-0.364, 0.256):
                with at(x, -0.081, 0.494, tilt=pi / 2):
                    cyl("oak", 0, 0, 0, 0.048, 0.502)
                    cyl("ivory", 0, 0, 0, 0.052, 0.422)
            for i in range(5):
                box("nut", 0.158 - i * 0.081, -0.061, 0.478, 0.019, jitter(0.12, 0.28), 0.009)
            box("red", 0.121, -0.222, 0.477, 0.065, 0.061, 0.012)
            scroll(-0.17, 0.218, 0.507, 0.83, 0.04)
            cyl("iron", 0.496, -0.178, 0.485, 0.119, 0.063, 10)
            cyl("black", 0.496, -0.177, 0.523, 0.081, 0.018, 10)
            cyl("patina", 0.492, 0.168, 0.548, 0.095, 0.19)
            for i in (-1, 1):
                pipe("lightwood", [(0.498, 0.162, 0.522), (0.495 + i * 0.091, 0.152, 0.894)], 0.019)
                blob("black", 0.495 + i * 0.091, 0.152, 0.911, 0.026, 0.026, 0.07)
            herbs(-0.532, -0.012, 0.46, 0.619)


def treasure(g):
    with grid(3.55, 3.22, 0.034, 0.153), g.assembly("chest"):
        box("wine", 0, 0, 0.177, 0.819, 0.487, 0.344)
        for z in (0.071, 0.31):
            box("brass", 0, 0, z, 0.839, 0.506, 0.049)
        for x in (-0.337, 0.337):
            box("red", x, 0, 0.18, 0.104, 0.517, 0.338)
            for z in (0.079, 0.278):
                blob("gold", x, -0.261, z, 0.025)
        box("gold", 0, -0.27, 0.248, 0.146, 0.045, 0.143)
        box("black", 0, -0.303, 0.246, 0.037, 0.029, 0.058)
        with at(0, 0.234, 0.331, tilt=-1.87):
            box("red", 0, -0.241, 0, 0.836, 0.502, 0.102)
            box("velvet", 0, -0.247, -0.048, 0.686, 0.376, 0.04)
            for y in (-0.465, -0.048):
                box("gold", 0, y, 0, 0.842, 0.044, 0.132)
            for x in (-0.352, 0.352):
                box("brass", x, -0.242, 0, 0.047, 0.477, 0.124)
            with at(0, -0.241, -0.07, pi / 4):
                box("gold", 0, 0, 0, 0.167, 0.167, 0.026)
                box("jade", 0, 0, -0.011, 0.104, 0.104, 0.036)
        for i in range(21):
            x, y = jitter(-0.321, 0.312), jitter(-0.19, 0.12)
            blob(
                pick(["gold", "gold", "tonic", "mint"]),
                x,
                y,
                0.346 + 0.106 * (1 - abs(x) * 3),
                0.086,
                0.069,
                0.08,
            )
        for x, y in [
            (-0.218, -0.122),
            (0.127, -0.176),
            (-0.169, -0.416),
            (0.194, -0.382),
            (0.015, -0.543),
        ]:
            z = 0.464 if y > -0.21 else 0.089
            with at(x, y, z, jitter(-0.44, 0.44)):
                blob("gold", 0, 0, 0, 0.127, 0.066, 0.063, level=2)
                for s in (-1, 1):
                    blob("gold", s * 0.094, 0, 0.033, 0.048, 0.065, 0.056)


def alchemy(g):
    with g.assembly("runner"):
        box("velvet", 2.75, -2.8, 0.021, 2.70, 2.801, 0.042)
    furnace(g)
    lantern(g, 4.498, 0.087, 0)
    lantern(g, 0.087, 3.48, pi / 2)
    with grid(2.212, 0.161), g.assembly("shelf"):
        box("black", 0, 0, 0.736, 1.389, 0.104, 1.429)
        for x in (-0.691, 0.691):
            box("red", x, -0.053, 0.743, 0.079, 0.31, 1.481)
        for j in range(5):
            h = 0.113 + j * 0.336
            box("nut", 0, -0.074, h, 1.535, 0.357, 0.068)
            box("gold", 0, -0.252, h, 1.533, 0.024, 0.028)
            if j == 4:
                break
            for i in range(6):
                x = (i - 2.5) * 0.213
                with g.assembly("flask"):
                    if (i + j) % 3 == 0:
                        gourd(x, -0.126, h + 0.033, 0.547, "amber" if j % 2 else "mint")
                    else:
                        d.flask(
                            x,
                            -0.126,
                            h + 0.033,
                            ("tonic", "ivory", "ruby", "glass", "mint")[(i + j * 2) % 5],
                            jitter(0.513, 0.595),
                            i % 2,
                        )
    with grid(3.785, 0.18, 0.93), g.assembly("scroll"):
        box("velvet", 0, 0, 0, 0.616, 0.038, 1.178)
        for sign in (-1, 1):
            box("gold", 0, 0, sign * 0.583, 0.766, 0.059, 0.042)
            box("brass", sign * 0.261, -0.022, 0, 0.029, 0.015, 1.138)
        hoop("gold", 0, -0.041, 0.087, 0.191, 0.024, True)
        for i in range(6):
            with at(0, -0.045, 0.084, roll=i * pi / 3):
                d.panel("gold", [(0, 0), (-0.049, 0.085), (0, 0.151), (0.049, 0.085)], 0, 0.011)
    desk(g)
    treasure(g)
    for x, y, s in [(0.379, 3.35, 1), (0.493, 2.637, 1.09)]:
        with grid(x, y, scale=s), g.assembly("stores"):
            lathe(
                "jade",
                0,
                0,
                0,
                [(0.176, 0), (0.239, 0.14), (0.249, 0.343), (0.128, 0.47), (0.155, 0.51)],
            )
            cyl("red", 0, 0, 0.51, 0.195, 0.093, 10)
            hoop("gold", 0, 0, 0.485, 0.188, 0.018)
            with at(0.156, -0.165, 0.242, pi / 4, roll=pi / 4):
                box("red", 0, 0, 0, 0.198, 0.032, 0.198)
                box("gold", 0, -0.024, 0, 0.089, 0.021, 0.089)
    with grid(0.927, 3.18), g.assembly("stores"):
        lathe("oak", 0, 0, 0, [(0.186, 0), (0.27, 0.32), (0.236, 0.31), (0.17, 0.09)])
        for z in (0.06, 0.18, 0.31):
            hoop("lightwood", 0, 0, z, 0.183 + 0.257 * z, 0.025)
        herbs(0, 0, 0.214, 1.17)
    with g.assembly("flask"):
        gourd(1.912, -3.165, 0.042, 0.72, "cordial")
    with g.assembly("flask"):
        d.flask(2.56, -3.64, 0.042, "tonic", 0.706, 2)
    with g.assembly("tome"):
        d.tome(1.693, -4.381, 0.008, "book", 0.966, 0.294)
    with g.assembly("scroll"):
        scroll(1.21, -2.479, 0.091, 0.817, 0.44)
        scroll(3.08, -4.467, 0.083, 0.78, 0.33)


def bridge(g):
    with grid(5.12, 3, angle=pi / 2 - 0.19), g.assembly("gate"):
        for x in (-0.646, 0.646):
            box("patina", x, 0, 0.116, 0.349, 0.445, 0.23)
            box("lime", x, 0, 0.252, 0.401, 0.467, 0.086)
            box("jade", x, 0, 0.388, 0.194, 0.303, 0.244)
        # Leave the sill flush, with the lowest arc sunk into the stone.
        for mat, r, y, w in [
            ("jade", 0.797, 0, 0.157),
            ("lime", 0.788, -0.078, 0.124),
            ("brass", 0.874, -0.154, 0.033),
            ("patina", 0.703, -0.155, 0.041),
        ]:
            pipe(
                mat,
                [(r * sin(t), y, 0.663 + r * cos(t)) for t in np.linspace(-2.39, 2.39, 51)],
                w,
                n=12,
            )
        box("red", 0, -0.19, 1.453, 0.476, 0.098, 0.167)
        box("gold", 0, -0.249, 1.467, 0.366, 0.021, 0.045)
        for x in (-0.154, 0.154):
            blob("brass", x, -0.217, 1.546, 0.046)
    with grid(7.18, 2.21), g.assembly("door"):
        box("wood", 0, 0, 0.766, 1.228, 0.211, 1.531)
        for s in (-1, 1):
            x = s * 0.253
            box("red", x, -0.119, 0.682, 0.485, 0.082, 1.32)
            box("wine", x, -0.165, 0.334, 0.372, 0.035, 0.474)
            box("paper", x, -0.165, 0.996, 0.392, 0.039, 0.53)
            for j in (-1, 0, 1):
                box("wood", x + j * 0.108, -0.203, 1.003, 0.037, 0.044, 0.562)
                box("wood", x, -0.208, 1.003 + j * 0.147, 0.411, 0.044, 0.036)
            for z in (0.086, 0.654, 1.309):
                box("brass", x, -0.182, z, 0.502, 0.052, 0.041)
            box("nut", 0.551 * s, 0, 0.756, 0.12, 0.369, 1.516)
            hoop("gold", 0.114 * s, -0.235, 0.603, 0.066, 0.02, True)
            blob("brass", 0.114 * s, -0.213, 0.663, 0.042)
        box("jade", 0, -0.024, 1.442, 1.336, 0.277, 0.167)
        with at(0, 0, 1.568):
            for i in range(-5, 6):
                x = i * 0.133
                pipe(
                    "patina",
                    [
                        (x, -0.279, 0.11 * x * x),
                        (x, 0, 0.096 + 0.11 * x * x),
                        (x, 0.246, 0.11 * x * x),
                    ],
                    0.081,
                )
            pipe("gold", [(i * 0.13, -0.271, 0.002 * i * i) for i in range(-6, 7)], 0.038)
    with g.assembly("seal"), grid(*d.TRAP, angle=pi / 4):
        cyl("wine", 0, 0, 0.014, 0.471, 0.033, 8)
        cyl("velvet", 0, 0, 0.035, 0.393, 0.021, 8)
    with g.assembly("sword"), grid(5.94, 3.56, 0.047, 0.29):
        d.prism(
            "silver",
            [(-0.216, -0.071), (0.352, -0.052), (0.538, 0), (0.352, 0.053), (-0.216, 0.068)],
            0,
            0.032,
        )
        pipe("tonic", [(-0.218, 0, 0.039), (0.416, 0, 0.044)], 0.017)
        pipe("brass", [(-0.219, 0, 0.025), (-0.467, 0, 0.025)], 0.043)
        box("jade", -0.339, 0, 0.042, 0.147, 0.084, 0.059)
        for s in (-1, 1):
            pipe(
                "gold",
                [(-0.216, 0, 0.049), (-0.233, 0.117 * s, 0.045), (-0.148, 0.191 * s, 0.051)],
                0.038,
            )
        blob("gold", -0.486, 0, 0.025, 0.062)
        pipe("red", [(-0.48, 0, 0), (-0.527, 0.091, 0), (-0.476, 0.232, 0)], [0.022, 0.033, 0.057])


def lotus(g, x, y, z, s):
    with g.assembly("lotus"), at(x, y, z, scale=s):
        for k in range(2):
            for i in range(7):
                with at(0, 0, 0, tau * (i + k / 2) / 7):
                    t = 0.19 - k * 0.071
                    d.ribbon(
                        "ruby" if k == 0 else "red",
                        [(0, 0, 0), (0, t * 0.67, 0.05), (0, t, 0.124 + k * 0.049)],
                        [0.044, 0.079, 0.004],
                        (1, 0, 0),
                        (0, -0.25, 0.25),
                        "Petals",
                    )
        blob("gold", 0, 0, 0.124, 0.054, level=2)


def spring(g):
    with g.assembly("portal"), grid(*d.STAIRS):
        cyl("patina", 0, 0, 0.011, 0.672, 0.033, 32)
        cyl("jade", 0, 0, 0.035, 0.597, 0.019, 40)
        for i in range(4):
            with at(0, 0, 0, pi / 4 + i * pi / 2):
                post(0, -0.694, 0, 0.201)
                blob("glint", 0, -0.694, 0.295, 0.049)
    with grid(9.487, 1.739), g.assembly("fountain"):
        lathe(
            "lime",
            0,
            0,
            0,
            [
                (0.667, 0),
                (0.697, 0.071),
                (0.53, 0.152),
                (0.69, 0.289),
                (0.69, 0.343),
                (0.577, 0.343),
                (0.521, 0.192),
            ],
            56,
        )
        for r, z, m, w in [
            (0.671, 0.094, "patina", 0.033),
            (0.651, 0.266, "jade", 0.022),
            (0.69, 0.332, "ivory", 0.037),
            (0.599, 0.334, "gold", 0.016),
        ]:
            hoop(m, 0, 0, z, r, w, n=56)
        for i in range(16):
            with at(0, 0, 0, tau * i / 16):
                blob("edge", 0, -0.594, 0.196, 0.102, 0.053, 0.089, level=2)
        cyl("water", 0, 0, 0.289, 0.604, 0.056, 64)
        with at(0, 0, 0, pi / 4):
            for x, y, r in [(-0.34, -0.146, 0.162), (0.298, -0.238, 0.146), (0.414, -0.044, 0.101)]:
                cyl("mint", x, y, 0.321, r, 0.014, 12)
                lotus(g, x, y, 0.336, r / 0.164)
            lathe(
                "patina",
                0,
                0.216,
                0.315,
                [
                    (0.19, 0),
                    (0.105, 0.143),
                    (0.126, 0.251),
                    (0.25, 0.319),
                    (0.207, 0.36),
                    (0.1, 0.298),
                ],
            )
            hoop("gold", 0, 0.216, 0.659, 0.237, 0.019)
            cyl("water", 0, 0.216, 0.661, 0.211, 0.033)
            pipe(
                "spray",
                [(0, 0.216, 0.656), (0, 0.218, 0.85), (0.027, 0.219, 0.947)],
                [0.067, 0.033, 0.008],
            )
            for i in (-1, 0, 1):
                pipe(
                    "spray",
                    [
                        (
                            i * (0.153 + 0.083 * t),
                            0.033 + abs(i) * 0.052 - 0.189 * t,
                            0.69 + 0.085 * t - 0.461 * t * t,
                        )
                        for t in np.linspace(0, 1, 12)
                    ],
                    [0.063 if i == 0 else 0.037] * 12,
                )
                blob("foam", 0.231 * i, -0.146, 0.328, 0.083, 0.065, 0.038)
            for i in range(9):
                blob("spray", jitter(-0.18, 0.18), 0.213, jitter(0.71, 0.97), jitter(0.014, 0.033))
    with grid(10.737, 0.897), g.assembly("altar"):
        for z, w, h, mat in [
            (0.048, 1.33, 0.096, "slate"),
            (0.127, 1.22, 0.062, "ivory"),
            (0.233, 1.063, 0.153, "jade"),
            (0.369, 0.991, 0.231, "lime"),
            (0.492, 1.109, 0.066, "brass"),
            (0.574, 1.211, 0.119, "ivory"),
        ]:
            box(mat, 0, 0, z, w, w * 0.57, h)
        box("red", 0, -0.092, 0.649, 0.379, 0.59, 0.036)
        box("velvet", 0, -0.376, 0.469, 0.379, 0.046, 0.356)
        hoop("gold", 0, -0.41, 0.47, 0.112, 0.024, True)
        lathe("bronze", 0, 0, 0.658, [(0.115, 0), (0.161, 0.047), (0.187, 0.137), (0.142, 0.199)])
        hoop("gold", 0, 0, 0.858, 0.159, 0.027)
        for i in (-1, 0, 1):
            pipe("nut", [(0.036 * i, 0, 0.852), (0.106 * i, 0, 1.191)], 0.016)
            fire(g, 0.106 * i, 0, 1.171, 0.093)
        for s in (-1, 1):
            for x, y, z, h in [(0.41 * s, 0, 0.636, 0.301), (0.5 * s, -0.371, 0.151, 0.218)]:
                cyl("brass", x, y, z + 0.029, 0.102, 0.058)
                cyl("red", x, y, z + 0.052 + h / 2, 0.065, h)
                fire(g, x, y, z + 0.039 + h, 0.224 if h > 0.26 else 0.159)

    with grid(8.535, 3.514, angle=pi / 4), g.assembly("taihu"):
        # A pair of perforations seen through a contorted scholar's stone.
        for x, z, w, h in [(-0.053, 0.382, 0.283, 0.238), (0.08, 0.741, 0.212, 0.191)]:
            path = [
                (x + w * cos(a) + jitter(-0.041, 0.041), 0.05 * sin(2 * a), z + h * sin(a))
                for a in np.arange(12) * tau / 12
            ]
            pipe("mortar", path, [jitter(0.102, 0.159) for _ in path], True)
        for x, z, r in [
            (-0.23, 0.14, 0.216),
            (0.166, 0.131, 0.19),
            (-0.266, 0.591, 0.146),
            (0.225, 0.921, 0.137),
            (-0.13, 0.904, 0.118),
        ]:
            blob("slate", x, 0, z, r, r * 1.194, r * 1.22, 0.257, 2)
        rp.moss(0.183, 0, 1.019, 0.163, 0.136, 0.053)
        rp.ferns(-0.249, -0.116, 0.088, 0.307)


def pine(g, root_x, root_y, root_z, scale, angle):
    with grid(root_x, root_y, root_z, angle, scale), g.assembly("pine"):
        trunk = [
            (0, 0, 0),
            (-0.223, 0, 0.526),
            (-0.07, 0.017, 1.11),
            (-0.293, 0.008, 1.474),
            (-0.156, 0, 1.84),
            (0.163, 0, 2.299),
        ]
        pipe("wood", trunk, [0.162, 0.119, 0.117, 0.09, 0.067, 0.037])
        for j, x, z, w in [
            (1, -0.86, 1.021, 0.53),
            (2, 0.638, 1.448, 0.536),
            (3, -0.92, 1.862, 0.691),
            (4, 0.66, 1.985, 0.459),
            (5, 0.062, 2.335, 0.675),
        ]:
            y = jitter(-0.12, 0.12)
            pipe("wood", [trunk[j], (x * 0.72, y, z - 0.26), (x, y, z)], [0.071, 0.054, 0.025])
            rp.moss(x, y, z, w, w * 0.623, w * 0.258)
            rp.moss(x + 0.12, y - 0.083, z + 0.099, w * 0.61, w * 0.56, w * 0.213)


def plum(g, root_x, root_y, root_z, scale, angle):
    with grid(root_x, root_y, root_z, angle, scale), g.assembly("plum"):
        trunk = [
            (0, 0, 0),
            (0.245, -0.006, 0.411),
            (0.104, 0, 0.912),
            (0.28, 0, 1.216),
            (0.189, 0, 1.81),
        ]
        pipe("wood", trunk, [0.091, 0.084, 0.061, 0.048, 0.019])
        for j, x, z in [
            (1, -0.487, 0.929),
            (2, 0.76, 1.263),
            (3, -0.354, 1.687),
            (3, 0.683, 1.871),
            (4, 0.062, 2.036),
        ]:
            for i in range(3):
                dx, dy, dz = jitter(-0.27, 0.27), jitter(-0.29, 0.22), jitter(-0.16, 0.21)
                end = (x + dx, dy, z + dz)
                pipe("wood", [trunk[j], (x * 0.68, dy / 2, z - 0.21), end], [0.035, 0.026, 0.011])
                for k in range(8):
                    blob(
                        pick(["ruby", "ruby", "red", "ivory"]),
                        x + dx + jitter(-0.16, 0.167),
                        dy + jitter(-0.101, 0.1),
                        z + dz + jitter(-0.122, 0.135),
                        jitter(0.05, 0.126),
                        level=2,
                    )


def garden(g):
    pine(g, 9.323, 0.364, 0, 1.18, pi / 4)
    pine(g, -0.278, 0.699, -0.342, 0.898, pi / 4)
    pine(g, 4.383, 5.065, -1.624, 0.658, pi / 4)
    with g.assembly("bluff"):
        blob("mortar", 4.371, -4.986, -1.568, 0.467, 0.442, 0.791, 0.12, 2)
    plum(g, 11.635, -0.025, 0, 1.187, pi / 4)
    plum(g, -0.22, 3.13, -0.19, 1.079, pi * 1.25)
    plum(g, 7.91, 1.16, 0, 0.893, pi * 1.25)
    with g.assembly("bamboo"):
        for x, y in [(8.14, 1.71), (8.362, 0.439), (11.442, 2.147), (4.951, 0.57)]:
            for i in range(4):
                with grid(
                    x + jitter(-0.19, 0.19),
                    y + jitter(-0.18, 0.199),
                    angle=jitter(0, pi),
                    scale=jitter(0.66, 1.073) * (0.41 if x > 11 else 1),
                    roll=jitter(-0.219, 0.219),
                ):
                    cyl("fern", 0, 0, 0.649, 0.032, 1.298, 8)
                    for j in range(1, 5):
                        cyl("sunleaf", 0, 0, 0.294 * j, 0.045, 0.038, 8)
                        if j > 1:
                            herbs(0, 0, 0.294 * j, 0.652)
    with g.assembly("shrubs"):
        for x, y in [
            (8.15, 1.44),
            (8.23, 0.42),
            (8.82, 0.372),
            (11.35, 2.105),
            (11.46, 3.98),
            (0.086, 0.362),
            (4.929, 0.297),
            (4.904, 1.906),
        ]:
            rp.moss(x, -y, 0.041, 0.29, 0.21, 0.131)
            rp.ferns(x, -y, 0.052, 0.502)
        for x, y in [
            (0.05, 5.291),
            (2.318, 5.293),
            (4.843, 5.29),
            (8.1, 4.5),
            (9.651, 4.52),
            (11.76, 4.451),
            (11.804, 1.749),
            (11.816, 0.08),
        ]:
            rp.moss(x, -y, -0.334, 0.351, 0.294, 0.173)
            rp.drape(x, -y, -0.34, jitter(0.52, 1.13), 0.295)
