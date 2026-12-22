"""Cast isolated Blender meshes at the exact native texel centers."""

from math import ceil, floor
from types import SimpleNamespace

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from atlas_v8 import HALF, PIXEL, RISE, encode, phase_origin
from effects_v8 import repair
from render import color, fx, px, rp

DIRECTIONS = rp.CARDINAL
RAY = Vector((-np.sqrt(3 / 8), np.sqrt(3 / 8), -0.5))


def raster(geo, phase):
    u0, v0 = phase_origin(phase)
    points = np.array(geo.vertices)
    x, y, z = points.T
    u, v = u0 + HALF * (x + y), v0 + (HALF / 2) * (x - y) - RISE * z
    x0, y0 = floor(u.min()) - 4, floor(v.min()) - 4
    w, h = ceil(u.max()) - x0 + 4, ceil(v.max()) - y0 + 4
    rows, cols = np.mgrid[:h, :w]
    a = (x0 + cols + 0.5 - u0) / (2 * HALF)
    b = (y0 + rows + 0.5 - v0 + 4 * RISE) / HALF
    starts = np.stack((a + b, a - b, np.full_like(a, 4)), axis=2).astype(np.float32)
    n = np.zeros_like(starts)
    pos = np.zeros_like(starts)
    face = np.full((h, w), -1, np.int32)
    tree = BVHTree.FromPolygons(geo.vertices, geo.faces)
    for j, start in enumerate(starts.reshape(-1, 3)):
        point, normal, i, _ = tree.ray_cast(Vector(start), RAY)
        if i is not None:
            row, col = divmod(j, w)
            face[row, col] = i
            pos[row, col] = point
            n[row, col] = -normal if normal.dot(RAY) > 0 else normal
    part = np.asarray(geo.parts)[face]
    mat, kind, owner = map(np.asarray, zip(*geo.tags))
    return SimpleNamespace(
        live=face >= 0,
        part=part,
        anchor=(u0 - x0, v0 - y0),
        pos=pos,
        n=n,
        rows=rows + y0,
        cols=cols + x0,
        mat=mat[part],
        kind=kind[part],
        group=np.asarray(geo.groups)[part],
        material=np.array(list(rp.INDEX))[mat[part]],
        owner=owner[part],
        variant=geo.variant,
    )


def swatches():
    # A single swatch per pigment. The geometric normal is never an input.
    ramps = rp.RAMP.copy()
    for name, ramp in px.RAMPS.items():
        ramps[rp.INDEX[name]] = [color(c) for c in ramp.split()]
    palette = ramps[:, 1] * 0.32 + ramps[:, 2] * 0.68
    for k, v in {
        "wood": "894832",
        "nut": "ad5833",
        "oak": "c4763b",
        "rock": "74818a",
        "deep": "3e4a60",
        "basalt": "303b53",
        "ivory": "e7dccb",
        "black": "101528",
        "pane": "b98553",
        "water": "36bcc8",
        "paper": "f6cc90",
        "red": "d4382c",
        "fern": "63833e",
        "moss": "59823b",
        "leaf": "5b893e",
        "fir": "3f7439",
        "shadow": "336137",
    }.items():
        palette[rp.INDEX[k]] = color(v)
    return palette


PIGMENTS = swatches()


def pigment(p):
    base = PIGMENTS[p.mat]
    x, y, z = np.moveaxis(p.pos, -1, 0)
    x = x + 3.01 * p.variant
    deck = (p.kind == "floor") & np.isin(
        p.material, ["honey", "sand", "ochre", "blue", "slate", "slate2", "edge"]
    )
    timber = np.isin(p.material, ["sand", "honey", "ochre"])
    wood = np.isin(p.material, ["wood", "nut", "oak", "lightwood"]) | timber
    grain = fx.noise(1.53 * x + z * 3.4, 22 * y + z * 17.1, 26)
    base[wood & (grain > 0.73)] *= [0.94, 0.89, 0.89]
    stone = deck & ~timber
    base[stone & (fx.noise(x * 3.9, y * 4.3, 27) > 0.71)] *= [0.945, 0.957, 0.972]
    bark = np.isin(p.kind, ["pine", "maple", "ginkgo"])
    ridge = fx.noise((x + y) * 23 + 0.56 * np.sin(z * 7), z * 3.25, 53)
    base[bark] = np.array([color(c) for c in ("663239", "934b36", "b26943")])[
        np.digitize(ridge[bark], [0.32, 0.69])
    ]
    # Blend to a common border in the unlit pigment field.
    margin = np.minimum(0.5 - np.abs(p.pos[..., 0]), 0.5 - np.abs(y))
    weight = np.clip((margin - 0.024) * 6, 0, 1)
    for name, words in [
        ("earth", "bf8558 c9905e d49960 d99f68"),
        ("trail", "986c4c af8057 c49663 cfa670"),
    ]:
        area = p.kind == name
        if area.any():
            n = 0.64 * fx.noise(
                x[area] * 3.2 + 7.31, y[area] * 2.7 + 3.44, 29
            ) + 0.36 * fx.noise(x[area] * 11.1 + 2.21, y[area] * 10.7 + 1.7, 29)
            base[area] = np.array([color(c) for c in words.split()])[
                np.digitize(0.51 + (n - 0.51) * weight[area], [0.31, 0.45, 0.66])
            ]
    rock = np.isin(p.group, ["cliffs", "garden"])
    if rock.any():
        soil = p.material == "silhouette"
        field = fx.noise(x * 1.16 + y * 0.24, y * 1.32, 31)
        # Distinct soil and moss pigments, never a slope-dependent rock ramp.
        base[rock & soil] = color("ad7952")
        base[rock & soil & ((field - 0.52) * weight > -0.09)] = color("728638")
        base[rock & ~soil & (field > 0.64)] = color("657e3c")
    return base


def strokes(p, tile):
    x, y, z = np.moveaxis(p.pos, -1, 0)
    ink = np.zeros_like(p.live)
    joint = ink.copy()
    floor = np.isin(p.kind, ["floor", "earth", "trail"])
    wet = np.isin(p.material, ["spray", "foam", "water", "fire", "hot", "ember"])
    for d in DIRECTIONS:

        def other(a, direction=d):
            return np.roll(a, direction, axis=(0, 1))

        shared = p.live & other(p.live)
        diff = shared & (p.part != other(p.part)) & ~(wet | other(wet))
        diff &= ~((p.kind == "wall") & (p.mat == other(p.mat)))
        jump = other(z) - z
        ink |= diff & (jump > 0.064) & ~((p.kind == "cliffs") & (jump < 0.14))
        joint |= (
            diff
            & (p.part > other(p.part))
            & (np.abs(jump) < 0.062)
            & ((p.kind != "cliffs") & ~(floor & (p.kind == "earth")))
        )
        joint |= (
            shared
            & (p.part == other(p.part))
            & (p.n[..., 2] < 0.5)
            & (other(p.n[..., 2]) > 0.95)
            & ~floor
            & ~wet
        )
        edge = p.live & ~other(p.live)
        if tile:
            # Never ink a cut through a continuous run or the buried base of a tile.
            edge &= ~floor & (p.kind != "cliffs") & (z > 0.025)
            for coord in (x, -y):
                edge &= np.abs(abs(coord) - 0.5) > 0.027
        ink |= edge & ~wet
    if tile:
        # Only the north/west owner writes a shared stone or plank seam.
        near = (x + 0.5 < 0.027) | (-y + 0.5 < 0.027)
        joint |= near & (p.kind == "floor") & (z >= -0.001)
        # Internal end faces disappear under the adjacent surface. Do not
        # outline the silhouette or the hidden return of a continuous course.
        border = (np.abs(abs(x) - 0.5) < 0.032) | (np.abs(abs(y) - 0.5) < 0.032)
        run = np.isin(p.kind, ["wall", "roof", "window", "cliffs"])
        ink &= ~(border & run)
        joint &= ~(border & run)
    ink = px.thin(ink)
    ink &= ~px.isolated(ink)
    joint = px.thin(joint & ~ink)
    return ink, joint


def decorate(p, tile):
    base = pigment(p)
    ink, joint = strokes(p, tile)
    floor = np.isin(p.kind, ["floor", "earth", "trail"])
    base[joint & floor] *= 0.79
    base[joint & ~floor] *= 0.62
    base[ink] *= [0.38, 0.37, 0.43]
    p.emission = np.zeros_like(base)
    p.emission[p.material == "pane"] = (97, 80, 52)
    p.emission[(p.material == "paper") & (p.kind == "stone_lamp")] = (34, 22, 8)
    # Reject hidden background records before routing FX.
    p.material[~p.live] = ""
    p.kind[~p.live] = ""
    p.n[..., 1] *= -1
    out = np.zeros(p.live.shape, PIXEL)
    m = p.live
    out[m] = encode(base[m], p.n[m], p.pos[m, 2], p.emission[m])
    repair(out)
    return out
