"""Generate v7 sprays, domes and wind in a local, unoccluded planting space."""

from math import pi
from random import Random
from unittest.mock import patch

import numpy as np
from mathutils import Vector

import vegetation_v4 as v4
import vegetation_v5 as v5
import vegetation_v6 as v6
from atlas_v8 import HALF, PIXEL, RISE, UNIT, ZERO, H, N, W, coverage, encode
from effects_v8 import repair
from render import px, rp
from scenery import d, land
from surfaces_v8 import decorate, raster
from vegetation_v6 import PALETTES
from vegetation_v7 import FAN, TUFT, Plants, close_slots
from wind_v7 import Wind


class Stamps(Plants):
    """The v7 drawing primitives only need a camera and a list of leaf domes."""

    def __init__(self, variant):
        camera = d.scene.camera
        self.p = rp.Plate.__new__(rp.Plate)
        self.p.rotation = np.array(camera.rotation_euler.to_matrix())
        self.p.origin = np.asarray(camera.location)
        self.p.pitch = W / camera.data.ortho_scale
        self.rng = Random(9531 + variant)
        self.domains = []
        self.casters = []
        self.stock = []
        self.roots = []
        self.dome = None
        self.reed = False
        self.form = 0
        self.depth = 40

    clump = v5.Plants.clump

    def put(self, x, y, rgb, lip=0):
        self.stock.append((len(self.domains) - 1, x, y, self.depth, lip))

    def canes(self, x, y):
        for j, (dx, lean, h, step) in enumerate(
            [(-13, -5, 74, 8), (-3, -1, 92, 9), (5, 3, 66, 7), (15, 7, 84, 8)]
        ):
            axis = [x + dx + round(lean * (i / h) ** 1.4) for i in range(h)]
            base = 40 + (j % 3 - 1) * 0.044
            for i, u in enumerate(axis):
                self.depth = base - i * 0.0115
                if not i % step:
                    mid = i + min(step, h - i) // 2
                    dome = v5.Dome(
                        axis[mid] + 0.5,
                        y - mid,
                        1.6,
                        step * 0.6,
                        1.35,
                        base - mid * 0.0115,
                        0.58,
                    )
                    self.clump("culm", dome.x, dome.y, 1.5, dome.h, dome)
                for k in (0, 1):
                    self.put(u + k, y - i, None, -1 if i % step == 0 else 0)
            sign = 1 if j % 2 else -1
            for i, turn in ((h // 2, sign), (h * 4 // 5, -sign), (h - 1, sign)):
                u, v = axis[i], y - i
                self.depth = base - i * 0.0115 - 0.062
                end = u + turn * 8
                self.clump("twig", (u + end) / 2, v - 2, 5, 3)
                v4.Plants.line(self, u, v, end, v - 4, None)
                self.draw(
                    "bamboo", end, v - 3, v6.FANS[(j + i) % len(v6.FANS)], flip=turn < 0
                )
                if i == h - 1:
                    self.draw("bamboo", u - turn * 3, v - 5, v6.FANS[0], flip=turn > 0)


def trunk(geo, name):
    def crown(x, y, z, w, *args):
        pos = tuple(d.frame @ Vector((x, y, z)))
        geo.crowns.append((name, pos, w * d.frame.to_scale().x))

    with patch.object(d, "mesh", geo.mesh), patch.object(land, "foliage", crown):
        if name == "pine":
            land.pine(geo, 0, 0, 0, 0.81 if geo.variant else 0.97, bool(geo.variant))
        elif name == "maple":
            land.maple(geo, 0, 0, 0, 1.039)
        else:
            with geo.assembly("ginkgo"), d.grid(0, 0, 0, pi / 4, 0.9):
                d.pipe(
                    "wood",
                    [(0, 0, 0), (-0.07, 0, 0.54), (0.02, 0, 1.19), (-0.11, 0, 1.89)],
                    [0.115, 0.099, 0.069, 0.027],
                )
                for dx, z, radius in [
                    (-0.43, 1.03, 0.33),
                    (0.41, 1.2, 0.34),
                    (-0.28, 1.56, 0.32),
                    (0.23, 1.69, 0.29),
                    (-0.08, 1.97, 0.3),
                    (0.04, 1.29, 0.25),
                ]:
                    pos = (dx, -0.15 if abs(dx) < 0.07 else 0.02, z)
                    d.pipe(
                        "wood",
                        [(0, 0, z - 0.59), (dx * 0.73, 0, z - 0.27), pos],
                        [0.055, 0.045, 0.017],
                    )
                    crown(*pos, radius * 0.98 / 0.9)
    p = raster(geo, 0)
    return p.anchor, decorate(p, False)


def materials(plants, ids, x, y, depth, lip):
    # Ellipsoid gradients from the v5 canopy, evaluated at every native sample.
    domains = np.array(
        [
            (d.x, d.y, d.w, d.h, d.span, d.depth, d.tilt, *shape)
            for _, d, *shape in plants.domains
        ]
    )
    cx, cy, w, h, span, center, tilt, a, b, rx, ry = domains[ids].T
    u, v = (x - cx) / w, (cy - y) / h
    s, t = (x - a) / rx, (b - y) / ry
    shell = np.sqrt(np.maximum(0, 1 - u * u - v * v))
    bulge = np.sqrt(np.maximum(0, 1 - s * s - t * t))
    proxy = rp.unit(
        np.stack([u * span / w, v * span / h - tilt * shell, shell], axis=1)
    )
    local = rp.unit(np.stack([s, t, bulge], axis=1))
    p = plants.p
    n = rp.unit((0.61 * proxy + 0.39 * local) @ p.rotation.T + [0, 0, 0.29])
    n[:, 1] *= -1
    # Keep the original plant's depth plane at the root. The cap adds local relief.
    relief = span * shell * (0.79 + 0.16 * bulge) + tilt * (cy - y) + 1.3 * bulge
    cane = plants.species[ids] == "bamboo"
    surface = np.where(cane, depth, center) - relief / p.pitch
    z = (
        p.origin[2]
        + (H / 2 - y - 0.5) * p.rotation[2, 1] / p.pitch
        - surface * p.rotation[2, 2]
    )
    colors = np.zeros((len(domains), 3))
    inks = np.zeros_like(colors)
    for name, palette in PALETTES.items():
        at = plants.species == name
        # The tint belongs to the spray, independent of normal, lip and light.
        variant = (np.flatnonzero(at) * 37 + 13) % 11
        colors[at] = (0.78 * palette[2] + 0.22 * palette[3]) * (
            0.923 + 0.016 * variant[:, None]
        )
        inks[at] = palette[0]
    rgb = colors[ids]
    rgb[(plants.groups[ids] == "culm") & (lip < 0)] *= 0.61
    return rgb, inks[ids], n, z


def close_crown(body, edge, top):
    # A tiny cavity can be larger than v7's pinhole threshold after the
    # clumps move apart. Grow real spray samples into it before tracing ink.
    air = ~(body | edge)
    seeds = air & np.roll(~air, 1, 0) & np.roll(~air, 1, 1)
    for r, c in zip(*np.where(seeds)):
        if not air[r, c]:
            continue
        pocket = {(r, c)}
        todo = [(r, c)]
        for y, x in todo:
            if (
                len(pocket) > 12
                or y == 0
                or x == 0
                or y == air.shape[0] - 1
                or x == air.shape[1] - 1
            ):
                break
            for dy, dx in rp.CARDINAL:
                pos = y + dy, x + dx
                if air[pos] and pos not in pocket:
                    pocket.add(pos)
                    todo.append(pos)
        else:
            for y, x in pocket:
                air[y, x] = False
                for dy, dx in rp.CARDINAL:
                    edge[y + dy, x + dx] = False
            while pocket:
                count = len(pocket)
                for y, x in sorted(pocket):
                    src = [top[y + dy, x + dx] for dy, dx in rp.CARDINAL]
                    if max(src) >= 0:
                        top[y, x] = max(src)
                        body[y, x] = True
                        pocket.remove((y, x))
                assert len(pocket) < count


def outline(samples, ink, rows, cols, shape, wood):
    # The contour inherits the nearest real surface sample, including Z.
    top = np.full(shape, -1, np.int32)
    np.maximum.at(top, (rows, cols), np.arange(len(rows)))
    solid = top >= 0
    if not solid.any():
        return wood.copy()
    # Seal narrow slots before tracing, including the interstices between sprays.
    body, edge = close_slots(
        np.where(solid, 0, -1), np.zeros(shape, np.int8), top, np.ones(shape, bool)
    )
    frame = wood.copy()
    for direction in rp.CARDINAL:
        at = edge & np.roll(body, direction, axis=(0, 1))
        top[at] = np.roll(top, direction, axis=(0, 1))[at]
    if coverage(wood).any():
        previous = edge.copy()
        close_crown(body, edge, top)
        body |= previous & ~edge
    live = (body | edge) & (top >= 0)
    live &= samples["height"][top] >= frame["height"]
    frame[live] = samples[top[live]]
    contour = edge & live
    contour &= ~px.isolated(contour)
    frame["albedo"][contour, :3] = ink[top[contour]]
    repair(frame)
    return frame


class LocalWind(Wind):
    def __init__(self, plants, ids, y):
        self.phase = np.array([0.0])
        self.owner = np.zeros(len(plants.domains), int)
        self.root = np.array([H // 2])
        self.height = np.array([max(1, H // 2 - y.min())])
        self.slow = np.isin(plants.species, ("maple", "pine", "ginkgo"))
        self.amplitude = np.select(
            [
                self.slow,
                np.isin(plants.species, ("box", "jade")),
                plants.species == "bamboo",
            ],
            [1.0, 1.35, 1.95],
            default=1.85,
        )
        for cid, (_, dome, cx, cy, *_) in enumerate(plants.domains):
            if (
                self.slow[cid]
                and np.hypot((cx - dome.x) / dome.w, (cy - dome.y) / dome.h) < 0.44
            ):
                self.amplitude[cid] = 0
        self.weight = self.weights(ids, y)
        self.ids = ids


def plant(lib, geo, name, uid):
    plants = Stamps(geo.variant)
    u, v = W // 2, H // 2
    tree = None
    if name in ("maple", "pine", "ginkgo"):
        tree = trunk(geo, name)
        for kind, pos, width in geo.crowns:
            x, y = plants.project(pos)
            plants.depth -= width * 0.58
            plants.pad(x, y, round(width * plants.p.pitch), kind)
    elif name in ("box", "jade"):
        plants.depth -= 0.19
        plants.pad(u, v - 10, 19 if name == "box" else 16, name)
    elif name == "bamboo":
        plants.canes(u, v)
    elif name.startswith("flowers_"):
        plants.flowers(u, v, name.split("_")[1])
    else:
        shape, w, h = {
            "grass": (TUFT, 14, 10),
            "fern": (FAN, 19, 13),
            "herb": (v6.ROSETTE, 16, 10),
        }[name]
        if geo.variant:
            w, h = w - 3, h - 2
            shape = v6.GRASS
        with plants.tuft_volume(u, v, w / 2, h):
            plants.draw(name, u, v - h // 2, shape, w, h, bool(geo.variant))

    plants.groups = np.array([d[0] for d in plants.domains])
    plants.species = np.where(
        np.isin(plants.groups, ["culm", "twig"]), "bamboo", plants.groups
    )
    ids, x, y, depth, lip = np.asarray(plants.stock).T
    ids, x, y = [a.astype(np.int32) for a in (ids, x, y)]
    rgb, ink, n, z = materials(plants, ids, x, y, depth, lip)
    if not tree:
        z = np.maximum(0.005, z)
    left, top, right, bottom = (
        int(x.min()) - 7,
        int(y.min()) - 5,
        int(x.max()) + 8,
        int(y.max()) + 6,
    )
    if tree:
        (ax, ay), bark = tree
        a, b = u - round(ax), v - round(ay)
        left, top = min(left, a), min(top, b)
        right, bottom = max(right, a + bark.shape[1]), max(bottom, b + bark.shape[0])
    wood = np.zeros((bottom - top, right - left), PIXEL)
    if tree:
        wood[b - top : b - top + bark.shape[0], a - left : a - left + bark.shape[1]] = (
            bark
        )
    wind = LocalWind(plants, ids, y)
    offsets = np.stack([wind.offsets(wind.field(i)) for i in range(N + 1)])
    assert (
        np.array_equal(offsets[0], offsets[-1])
        and np.max(abs(np.diff(offsets, axis=0))) <= 1
    )
    order = np.argsort(z, kind="stable")
    samples = encode(rgb, n, z)[order]
    rows, cols = y[order] - top, x[order] - left
    unique, sequence = np.unique(offsets[:-1], axis=0, return_inverse=True)
    poses = np.stack(
        [
            outline(samples, ink[order], rows, cols + shift[order], wood.shape, wood)
            for shift in unique
        ]
    )
    anchor = (u - left + 0.5, v - top + 0.5)
    k, r, c = np.where(coverage(poses))
    high = (poses["height"][k, r, c].astype(float) - ZERO) * UNIT
    a = (c + 0.5 - anchor[0]) / (2 * HALF)
    b = (r + 0.5 - anchor[1] + RISE * high) / HALF
    size = [round(float(2 * np.max(abs(axis)) + 0.04), 3) for axis in (b + a, b - a)]
    lib.add(
        uid, [(anchor, poses[sequence])], prop=name, footprint=size, animation=["wind"]
    )


def export_plants(lib, geometry):
    for name in (
        "pine",
        "maple",
        "ginkgo",
        "box",
        "jade",
        "grass",
        "fern",
        "herb",
        "bamboo",
        "flowers_pink",
        "flowers_lily",
        "flowers_red",
        "flowers_white",
    ):
        for variant in range(2 if name in ("pine", "grass") else 1):
            uid = name + ("_small" if variant else "")
            plant(lib, geometry(variant), name, uid)
