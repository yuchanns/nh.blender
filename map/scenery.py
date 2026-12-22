"""Geometry in cell units, with south mapped to negative world Y."""

import itertools
from collections import defaultdict
from math import cos, pi, sin, sqrt, tau
from random import Random
from unittest.mock import patch

import bpy
import numpy as np
import render_pixel as rp
import xian2_build as kit
import xian2_land as land
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from xian_build import at, blob, box, cyl, d, grid, hoop, lathe, pipe

rng = Random(6379)
DOORS = ("open_door", "closed_door", "doorway", "broken_door")
SIDES = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}


def camera(cx, cy, half):
    data = bpy.data.cameras.new("First level")
    data.type = "ORTHO"
    data.ortho_scale = rp.W / (sqrt(2) * half)
    cam = bpy.data.objects.new(data.name, data)
    d.scene.collection.objects.link(cam)
    d.scene.camera = cam
    cam.rotation_euler = (pi / 3, 0, pi / 4)
    cam.location = Vector((cx, -cy, 0)) + cam.rotation_euler.to_matrix() @ Vector((0, 0, 40))


def path(g, x, y, cells):
    with grid(x, y), g.assembly("floor"):
        box("rock", 0, 0, -0.59, 1, 1, 1.10)
        with g.assembly("trail"):
            box("paver", 0, 0, -0.066, 1, 1, 0.115)
        # Split joints at turns. The retaining course ends at each adjacent path cell.
        for i, (a, b) in enumerate(SIDES.values()):
            other = cells.get((x + a, y + b))
            if other and other["terrain"] in ("corridor", *DOORS):
                continue
            with at(0, 0, 0, -i * pi / 2):
                for j in (-1, 1):
                    box("mortar", j * 0.25, 0.444, -0.087, 0.499, 0.107, 0.197)
                    box(rng.choice(("slate", "blue")), j * 0.25, 0.444, 0.013, 0.492, 0.118, 0.041)
                if rng.random() < 0.46:
                    rp.moss(rng.uniform(-0.38, 0.38), 0.51, 0.028, 0.15, 0.104, 0.053)
        vertical = any(cells.get((x, y + j), {}).get("terrain") == "corridor" for j in (-1, 1))
        with at(0, 0, -0.006, rng.uniform(-0.124, 0.124) + (0 if vertical else pi / 2)):
            for offset in [-1, 1]:
                w = rng.uniform(0.19, 0.326)
                a = rng.uniform(-0.057, 0.057)
                with at(a, offset * 0.177, 0, (0.046 if (x + y) % 2 else -0.046) * offset):
                    d.prism(
                        rng.choice(("slate2", "paver", "slate", "edge")),
                        [
                            (-w + 0.061, -0.159),
                            (w - 0.046, -0.159),
                            (w, -0.05),
                            (w - 0.015, 0.125),
                            (w - 0.106, 0.153),
                            (-w + 0.019, 0.16),
                            (-w, 0.052),
                        ],
                        0,
                        0.024,
                    )


def deck(g, x, y, timber):
    with grid(x, y), g.assembly("floor"):
        box("wood" if timber else "rock", 0, 0, -0.61, 1, 1, 1.08)
        if timber:
            for k in range(3):
                box(
                    rng.choice(("honey", "sand", "sand", "ochre")),
                    0,
                    (k - 1) / 3,
                    -0.043,
                    1,
                    1 / 3,
                    0.086,
                )
        else:
            box(rng.choice(kit.stone + ("edge",)), 0, 0, -0.043, 1, 1, 0.086)


def gate(g, x, y, cell):
    kind = cell["terrain"]
    angle = pi / 2 if cell["orientation"] == "NS" else 0
    full = kind in ("open_door", "closed_door")
    with grid(x, y, angle=angle), g.assembly("gate"):
        box("rock", 0, 0, -0.558, 1, 1, 1)
        box("edge", 0, 0, -0.044, 1, 1, 0.092)
        box("oak", 0, 0, 0.02, 1, 0.228, 0.058)
        h = 1.23 if full else 0.48
        for side in (-1, 1):
            x0 = side * 0.466
            box("wood", x0, 0, h / 2, 0.131, 0.177, h)
            box("slate", x0, 0, 0.118, 0.188, 0.235, 0.236)
            box("nut", x0, 0, h - 0.041, 0.202, 0.237, 0.088)
        if full:
            box("nut", 0, 0, 1.238, 1.19, 0.242, 0.121)
            kit.tiles(g, 1.37, 1.316, 0.266, 0.117, 0.136, 0.041)
        if kind == "closed_door":
            with at(0, 0, 0.041, scale=0.849):
                kit.gate_leaf(g, 0.99, 1.33, True)
        elif kind == "open_door":
            with at(-0.558, 0.244, 0.047, 2.11, scale=0.804):
                kit.gate_leaf(g, 0.848, 1.304, False)
        elif kind == "broken_door":
            for i, height in enumerate([0.58, 0.285, 0.162]):
                box("oak", -0.354 + i * 0.114, 0, height / 2, 0.105, 0.081, height)


def walls(g, cells, wood):
    # Combine halves of matching oriented walls, so a corner shares its ridge.
    runs = defaultdict(list)
    for (x, y), c in cells.items():
        if c["terrain"] != "wall":
            continue
        with grid(x, y), g.assembly("wall"):
            box("rock", 0, 0, -0.62, 1, 1, 1.032)
            box("mortar", 0, 0, -0.065, 1, 1, 0.122)
        for side in c["orientation"]:
            dx, dy = SIDES[side]
            axis = int(bool(dy))
            fixed, start, sign = (x, y, dy) if axis else (y, x, dx)
            runs[axis, fixed].append(2 * start + min(0, sign))
    for (axis, fixed), pieces in runs.items():
        pieces.sort()
        begin = prev = pieces[0]
        for i in pieces[1:] + [pieces[-1] + 2]:
            if i != prev + 1:
                low, high = begin / 2, (prev + 1) / 2
                mid = (low + high) / 2
                x, y = (fixed, mid) if axis else (mid, fixed)
                near = []
                for j in range(int(low + 0.5), int(high + 0.5) + 1):
                    for side in (-1, 1):
                        key = (fixed + side, j) if axis else (j, fixed + side)
                        n = cells.get(key)
                        if (
                            n
                            and "room" in n
                            and n["terrain"] not in ("wall", *DOORS, "corridor", "stone")
                        ):
                            near.append((side, n["room"]))
                front = bool(near) and sum(k[0] for k in near) < 0
                timber = bool(near) and max(set(near), key=near.count)[1] == wood
                with grid(x, y, angle=axis * pi / 2):
                    wall_run(g, high - low, front, timber)
                begin = i
            prev = i


def wall_run(g, length, front, timber):
    bays = max(1, round(length / (1.55 if timber else 1.88)))
    with g.assembly("wall"):
        box("slate", 0, 0, 0.018, length, 0.738, 0.088)
        box("wood" if timber else "rock", 0, 0, 0.093, length, 0.387, 0.127)
    if front:
        with at(-length / 2, 0, 0.104):
            kit.fence(g, length, max(1, round(length)), 0.332 if timber else 0.276, timber)
        if not timber:
            with g.assembly("wall"):
                box("slate2", 0, 0, 0.197, length, 0.153, 0.207)
        return
    if not timber and length <= 2.51:
        with at(-length / 2, 0, 0.073):
            kit.fence(g, length, max(2, round(length)), 0.384)
        return
    if timber:
        with at(-length / 2, 0, 0, scale=0.85):
            w = length / 0.85
            posts = np.linspace(0, w, bays + 1)
            windows = [
                ((a + b) / 2, (b - a) * 0.687) for a, b in itertools.pairwise(posts) if b - a > 0.98
            ]
            kit.wall(g, w, posts, windows)
        kit.tiles(g, length + 0.233, 1.576, 0.437, 0.24, 0.159, 0.061)
        if length >= 2.5:
            with at(0, 0, -0.042):
                kit.lantern(g, 0 if bays % 2 == 0 else length / (2 * bays), 0, 0)
    else:
        with g.assembly("wall"):
            box("ivory", 0, 0, 0.51, length, 0.242, 0.973)
            box("slate", 0, 0, 0.158, length, 0.299, 0.31)
            box("mortar", 0, 0, 0.292, length, 0.322, 0.067)
            for k in np.linspace(-length / 2, length / 2, bays + 1):
                box("nut", k, 0, 0.542, 0.09, 0.266, 0.911)
            box("wood", 0, 0, 1.007, length, 0.312, 0.116)
        kit.tiles(g, length + 0.164, 1.092, 0.277, 0.136, 0.142, 0.03)


def stairs(g, up):
    if not up:
        with grid(-d.STAIRS[0] * 0.697, -d.STAIRS[1] * 0.697, scale=0.697):
            kit.descent(g)
        return
    with g.assembly("stairs_up"):
        for i in range(6):
            h = (i + 1) * 0.11
            x = 0.402 - 0.162 * i
            box("slate", x, 0, h / 2, 0.163, 0.86, h)
            box("lime", x + 0.008, 0, h - 0.026, 0.185, 0.847, 0.05)
            for side in (-1, 1):
                box("blue", x, 0.435 * side, h, 0.17, 0.097, 0.123)


def spring(g):
    with g.assembly("fountain"):
        cyl("water", 0, 0, 0.093, 0.439, 0.184, 32)
        for j in range(14):
            with at(0, 0, 0, j * tau / 14):
                box(rng.choice(("lime", "slate2", "edge")), 0, -0.438, 0.109, 0.204, 0.107, 0.232)
        for x, y, h in [
            (-0.32, 0.24, 0.47),
            (-0.168, 0.366, 0.84),
            (0.093, 0.372, 0.64),
            (0.277, 0.34, 0.395),
        ]:
            land.crag(x, -y, 0.002, 0.166, 0.147, h, "rock")
            rp.moss(x, y, h, 0.154, 0.122, 0.063)
        for i in range(5):
            x = -0.112 + i * 0.037
            pipe(
                "spray" if i % 3 else "foam",
                [
                    (x, 0.334, 0.654),
                    (x, 0.223, 0.664),
                    (x, 0.143, 0.601),
                    (x, 0.045, 0.409),
                    (x + 0.016, -0.012, 0.201),
                ],
                0.026,
            )
        for _ in range(8):
            blob(
                "foam",
                rng.uniform(-0.17, 0.115),
                rng.uniform(-0.088, 0.038),
                0.193,
                0.05,
                0.071,
                0.045,
            )
        with g.assembly("lotus"):
            for x, y in [(-0.226, -0.186), (-0.25, -0.071), (0.26, -0.108), (0.211, -0.208)]:
                cyl("leaf", x, y, 0.195, 0.084, 0.017, 10)
            for k in range(6):
                blob(
                    "ruby",
                    -0.221 + 0.04 * cos(tau * k / 6),
                    -0.175 + 0.04 * sin(tau * k / 6),
                    0.23,
                    0.03,
                    0.03,
                    0.049,
                )


def prop(g, style):
    if style % 3 == 0:
        with g.assembly("chest"):
            box("nut", 0, 0, 0.203, 0.687, 0.47, 0.406)
            box("oak", 0, 0, 0.402, 0.704, 0.49, 0.105)
            for x in (-0.232, 0.232):
                box("iron", x, 0, 0.234, 0.054, 0.515, 0.466)
            box("iron", 0, -0.244, 0.306, 0.698, 0.029, 0.044)
            box("lightwood", 0, -0.266, 0.282, 0.113, 0.044, 0.127)
            box("iron", 0, -0.292, 0.282, 0.038, 0.022, 0.051)
    elif style % 3 == 1:
        kit.jar(g, -0.079, 0.032, 0, "clay", 2.22)
        kit.jar(g, 0.213, -0.147, 0, "jade", 1.21)
    else:
        with g.assembly("basket"):
            lathe("lightwood", 0, 0, 0, [(0.19, 0), (0.31, 0.342), (0.26, 0.343), (0.21, 0.16)], 14)
            for j in range(5):
                hoop("oak", 0, 0, 0.054 + j * 0.066, 0.211 + 0.022 * j, 0.017)
            kit.old.herbs(0, 0, 0.244, 1.37)
            kit.old.herbs(0.1, 0.056, 0.259, 1.19)


def woodland(g, cells):
    with g.assembly("cliffs"):
        box("deep", 8, -6, -1.82, 48, 46, 0.62)
    for y in range(-6, 21):
        for x in range(-6, 25):
            if abs(x - y - 1) > 15 or abs(x + y - 14) > 19:
                continue
            tile = cells.get((x, y), {})
            if tile.get("terrain", "stone") != "stone":
                continue
            adjacent = any(
                cells.get((x + i, y + j), {}).get("terrain", "stone") != "stone"
                for i, j in SIDES.values()
            )
            size = 0.66 if adjacent else 0.83
            z = rng.uniform(-0.58, -0.3) if adjacent else rng.uniform(-0.85, 0.29)
            if y >= 12 and 4 <= x <= 12:
                z -= 0.395
            with g.assembly("cliffs"):
                land.crag(x, y, -1.64, size, size, z + 1.64, rng.choice(("rock", "deep", "rock")))
            if "object_glyph" in tile:
                with grid(x, y, z, scale=0.70):
                    prop(g, 2)
                continue
            if rng.random() < (0.58 if adjacent else 0.84):
                with g.assembly("garden" if adjacent else "canopy"):
                    radius = rng.uniform(0.36, 0.57) if adjacent else rng.uniform(0.69, 1.13)
                    land.foliage(x, -y, z + 0.039, radius, radius * 0.94, radius * 0.52)
            elif adjacent:
                with g.assembly("garden"):
                    rp.moss(x, -y, z, 0.33, 0.29, 0.114)
                    land.tuft(x + 0.174, y - 0.093, z, 0.46)
    for x, y, s, reverse in [
        (5.05, 15.21, 0.93, False),
        (10, 16.6, 0.92, True),
        (10, 1, 0.89, True),
        (16.85, 13.69, 0.92, False),
        (20, 9.9, 1.2, True),
        (0.3, 6.4, 0.75, False),
        (7.99, -0.92, 1.11, False),
        (2.3, 14.5, 1.04, True),
    ]:
        land.pine(g, x, y, -0.59, s, reverse)
    land.maple(g, 12.09, 12.61, -0.693, 1.039)


def cracked(g):
    with g.assembly("flagstone"):
        box("rock", 0, 0, 0.014, 0.821, 0.815, 0.028)
        d.prism(
            "slate2",
            [(-0.392, -0.39), (0.18, -0.39), (0.381, -0.168), (0.381, 0.392), (-0.392, 0.392)],
            0.024,
            0.057,
        )
        pipe(
            "deep",
            [
                (-0.325, 0.393, 0.061),
                (-0.112, 0.184, 0.061),
                (-0.166, 0.125, 0.061),
                (0.279, -0.283, 0.061),
            ],
            0.019,
        )
        pipe(
            "deep", [(0.057, -0.089, 0.061), (0.192, -0.016, 0.061), (0.386, -0.062, 0.061)], 0.017
        )


class Mountain(kit.Hillside):
    def __init__(self, cells):
        super().__init__()
        self.cells = cells

        self.springs = []

    def build(self, view):
        camera(*view)
        with patch.object(d, "mesh", self.mesh):
            woodland(self, self.cells)
            for (x, y), cell in self.cells.items():
                kind = cell["terrain"]
                if kind == "stone" or kind == "wall":
                    continue
                if kind == "corridor":
                    path(self, x, y, self.cells)
                    continue
                if kind in DOORS:
                    gate(self, x, y, cell)
                    continue
                if kind != "stairs_down":
                    deck(self, x, y, cell.get("room") == 6)
                with grid(x, y):
                    if kind in ("stairs_up", "stairs_down"):
                        stairs(self, kind == "stairs_up")
                    if kind == "fountain":
                        spring(self)
                        self.springs.append((x, -y, 0.21))
                    if "trap_glyph" in cell:
                        cracked(self)
                    if "object_glyph" in cell:
                        # Small parcels may sit on a loose flagstone. Leave its crack visible.
                        trap = "trap_glyph" in cell
                        with at(
                            -0.129 if trap else 0,
                            0.082 if trap else 0,
                            0.061 if trap else 0,
                            0.093,
                            scale=0.61 if trap else 0.93,
                        ):
                            prop(self, (x + 2 * y) % 3)
                    if cell.get("room") == 5 and kind.startswith("room"):
                        with self.assembly("earth"):
                            box("paver", 0, 0, 0.004, 1, 1, 0.008)
            walls(self, self.cells, 6)
            # Fit the drawers into the back wall, outside the room floor.
            with grid(1.48 - 2.212 * 0.836, 7.24 - 0.229 * 0.836, scale=0.836):
                kit.apothecary(self)
            for a, b, t in [(8.93, 3.74, 0.75), (13.76, 11.31, 0.61), (4.91, 12.82, 0.64)]:
                with patch.object(land, "ground", lambda x, y: -0.39):
                    land.bamboo(self, a, b, t)
            land.lantern(self, 11, 7, 0.077, 0.795)
            land.lantern(self, 18, 7, 0.103, 0.756)
            land.lantern(self, 14, 10, 0.071, 0.754)
            for x, y in [
                (11.32, 1.12),
                (14.56, 1.51),
                (17.65, 6.81),
                (15.21, 9.63),
                (11.28, 6.25),
                (14.75, 9.7),
                (12.53, 6.67),
                (4.13, 11.79),
            ]:
                with self.assembly("garden"):
                    rp.moss(x, -y, 0.066, 0.31, 0.136, 0.092)
                    rp.ferns(x - 0.06, -y, 0.089, 0.394)
            with self.assembly("garden"):
                for x, y in [(11.32, 3.51), (15.85, 3.26), (17.5, 3.25), (14.76, 0.47)]:
                    land.tuft(x, y, 0.16, 0.68)
                    rp.ferns(x, -y, 0.094, 0.652)
            with grid(11, 2, scale=0.817):
                kit.lantern(self, 0, 0, pi / 2)
            for x, y in [(6.72, 5.47), (9.42, 3.23), (12.2, 11.25), (14.7, 11.5), (1.21, 6.33)]:
                with self.assembly("garden"):
                    land.crag(x, y, -0.79, 0.521, 0.47, 0.952)
                    rp.moss(x, -y, 0.16, 0.326, 0.26, 0.121)
                    rp.drape(x, -y - 0.21, 0.131, 0.343, 0.126)
            with self.assembly("garden"):
                for i in range(27):
                    x, y = rng.choice([(12.75, 8), (15.24, 9), (16.43, 9), (7.25, 11), (10.21, 8)])
                    x += rng.uniform(-0.489, 0.487)
                    y += rng.uniform(-0.381, 0.381)
                    with grid(x, y, 0.021, rng.uniform(0, pi)):
                        blob("wine" if i % 3 else "red", 0, 0, 0, 0.061, 0.027, 0.013)

            # Put the wick on the post, never in the walking lane.
            with grid(6, 11, 0.448):
                with self.assembly("candles"):
                    cyl("iron", 0, 0, 0.019, 0.145, 0.055)
                    cyl("red", 0, 0, 0.126, 0.064, 0.188)
                kit.wick(self, 0, 0, 0.218, 0.249, 0.743, 0.86)
        print("Primitives and faces", len(self.tags), len(self.faces), flush=True)
        self.shadow = BVHTree.FromPolygons(self.vertices, self.solids)
        self.surface = BVHTree.FromPolygons(self.vertices, self.faces)
