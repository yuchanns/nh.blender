"""Single-sample daylight, contact shadows and local light transport."""

from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

import render_fx as fx
import render_pixel as rp
from xian2_build import Hillside
from xian_pixel import NEIGHBORS, lamp_response, removable
from xian_sky import color, mix

RAMPS = {
    "sand": "88423a b9663d d89357",
    "ochre": "884139 b96540 d38a52",
    "honey": "894838 b66546 de9a5b",
    "wood": "462833 743e2c 965539",
    "nut": "683035 994c2f c67438",
    "oak": "753730 b56135 e09248",
    "lightwood": "9d543b d18a46 fcc171",
    "leather": "683130 953f2a b85f3a",
    "clay": "853733 bd5634 de7943",
    "book": "213250 355678 4983a4",
    "jade": "14454c 1e7864 4ca37c",
    "paper": "d49663 f7cd89 fff3c6",
    "pane": "dea065 fbe7a9 fff6cd",
    "ivory": "aa958a e6d7bf fff9db",
    "slate": "55657b 889699 b5bdaf",
    "slate2": "58667e 939e9f c2c4ac",
    "blue": "596785 8f9faa b6c3bf",
    "edge": "636d85 9ca7ae d1d3c4",
    "lime": "7c8594 b1bab0 e8ead3",
    "paver": "6e7887 a7ada5 d9d4bb",
    "mortar": "46526c 6d8087 9ba99f",
    "rock": "354565 637380 8e9d92",
    "basalt": "1c2437 27384d 35465a",
    "deep": "212b3d 3c4960 56677b",
    "black": "111427 1c1b2d 282138",
    "iron": "312336 524051 75616a",
    "silver": "8a8da8 cedfdc f6ffff",
    "wine": "8f3734 af4930 e4b766",
    "red": "a52436 e23f2e ff7631",
    "water": "16677c 249fbc 4bdbd4",
    "spray": "42a8bb 78d3df aff5f4",
    "foam": "91dbe4 caf9ff f1fff9",
}
FOLIAGE = {
    "pine": "124347 146554 50a747",
    "garden": "185642 41983a aed94a",
    "maple": "9b2330 e23a23 ff822f",
    "bamboo": "185344 3e9231 a7d649",
    "lotus": "147558 67ba41 bced60",
}
DEFAULT_LEAF = "155340 358c3c 93cb42"
THIN = rp.thin
SHIFT = rp.shift


def shift(a, delta):
    # Trees now cross the frame edges. A wrapped neighbor would join distant banks.
    out = SHIFT(a, delta)
    for i, step in enumerate(delta):
        if step:
            sl = [slice(None)] * 2
            sl[i] = 0 if step > 0 else -1
            out[tuple(sl)] = a[tuple(sl)]
    return out


def thin(mask):
    return THIN(np.pad(mask, 1))[1:-1, 1:-1]


def blocks(mask):
    return mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:] & mask[:-1, :-1]


def isolated(mask):
    padded = np.pad(mask, 1)
    neighbors = np.logical_or.reduce([SHIFT(padded, offset) for offset in NEIGHBORS])
    return mask & ~neighbors[1:-1, 1:-1]


def strokes(p):
    with patch.object(rp, "shift", shift), patch.object(rp, "thin", thin):
        ink, crease, rim, warm = rp.linework(p)
    wet = p.is_mat("water spray foam")
    rock = p.is_kind("shore cliffs")
    # Adjacent faces of a continuous cliff share the same exterior stroke.
    for delta in rp.CARDINAL:
        ink &= ~(rock & shift(rock, delta) & (abs(p.depth - shift(p.depth, delta)) < 0.127))
        ink &= ~(wet & shift(wet, delta) & (p.owner == shift(p.owner, delta)))
    padded = np.pad(ink, 1)
    for y, x in zip(*np.where(blocks(padded))):
        if not padded[y : y + 2, x : x + 2].all():
            continue
        for a, b in ((y + 1, x + 1), (y + 1, x), (y, x + 1), (y, x)):
            if removable(padded, a, b):
                padded[a, b] = False
                break
        else:
            # Four diagonal arms all need the junction. Shift the SE
            # connection to the east, joining it to the NE branch.
            padded[y + 1, x + 1] = False
            padded[y + 1, x + 2] = True
    ink = padded[1:-1, 1:-1]
    ink &= ~isolated(ink)
    crease &= ~ink & ~wet
    rim &= ~crease & ~ink & ~wet
    return ink, crease, rim, warm


def texture(p, base, lines):
    top = p.n[:, :, 2] > 0.91
    deck = p.is_kind("floor") & top
    planks = deck & p.is_mat("sand honey ochre")
    seam, lip = np.zeros_like(deck), np.zeros_like(deck)
    for delta in rp.CARDINAL:
        joint = deck & shift(deck, delta)
        seam |= joint & (p.part > shift(p.part, delta))
        if delta[0] > 0:
            lip |= joint & (p.part != shift(p.part, delta))
    seam = thin(seam)
    base[seam] *= np.where(planks[seam, None], [0.81, 0.72, 0.72], [0.74, 0.80, 0.83])
    base[lip & ~seam] *= 1.075
    x, y, z = np.moveaxis(p.pos, -1, 0)
    grain = fx.noise(x * 1.53, y * 22, 26)
    base[planks & ~seam & (grain > 0.79)] *= [0.96, 0.917, 0.918]
    # The bindings of the mat are measured in the original diamond grid.
    mat = p.is_kind("runner")
    a, b = np.abs(x - 2.75), np.abs(y + 2.8)
    edge = np.minimum(1.36 - a, 1.395 - b)
    base[mat] = color("d9b669")
    base[mat & (np.floor((x + y) * 24) % 3 == 0)] *= [0.933, 0.9, 0.897]
    base[mat & ((edge < 0.115) | ((edge > 0.164) & (edge < 0.214)))] = color("407c66")
    base[mat & (edge > 0.023) & (edge < 0.053)] = color("b5d278")
    # Broken patches of thyme and sun-dried grass are locked to the ground.
    field = p.is_kind("meadow")
    a = fx.noise(x[field] * 1.31, y[field] * 1.44, 39)
    b = fx.noise(x[field] * 5.5, y[field] * 6.1, 121)
    c = fx.noise(x[field] * 0.48, y[field] * 0.341, 17)
    slopes = p.n[field, 2]
    tone = 0.51 * c + 0.31 * a + 0.18 * b + 0.354 * (slopes - 1)
    base[field] = np.array([color(s) for s in ("367a4c", "589a39", "7fb539", "a0c644", "b6cf55")])[
        np.digitize(tone, [0.22, 0.372, 0.545, 0.686])
    ]
    base[field & (z < -0.711)] *= [0.67, 0.72, 0.807]
    # Reuse the original connected vote for chunky foliage and hard glints.
    with patch.object(rp, "thin", thin), patch.object(rp, "shift", shift):
        detail = rp.paint(p, lines)
    tones = np.digitize(detail[p.plant, 0], [39, 105])
    indices = p.group[p.plant]
    leaves = np.zeros((len(indices), 3))
    for name, ramp in [("", DEFAULT_LEAF), *FOLIAGE.items()]:
        mask = indices == name if name else np.ones_like(indices, bool)
        leaves[mask] = np.array([color(c) for c in ramp.split()])[tones[mask]]
    base[p.plant] = leaves
    shiny = np.all(detail == [255, 255, 224], axis=-1) & p.is_mat("jade silver ruby")
    base[shiny] = detail[shiny]


def albedo(p, lines):
    ramps = rp.RAMP.copy()
    for name, ramp in RAMPS.items():
        ramps[rp.INDEX[name]] = [color(c) for c in ramp.split()]
    facing = rp.dot(p.n, rp.unit(np.array([0.59, -0.239, 0.947]))) + 0.37 * (p.ao - 0.79)
    band = np.digitize(facing, [0.057, 0.667])
    band[p.is_mat("pane paper " + rp.LIGHT)] = 2
    band[p.is_kind("wall") & p.is_mat("ivory")] = 2
    band[p.is_mat("water")] = 1
    base = ramps[p.mat, band]
    texture(p, base, lines)
    rim = lines[2]
    base[rim] = base[rim] * 1.106 + [21, 19, 16]
    return rp.byte(base)


def ink(rgb, lines):
    outline, crease, _, warm = lines
    dark = np.where(warm[..., None], color("38202a"), color("182c3b"))
    result = rgb.copy()
    result[crease] = 0.54 * dark[crease] + 0.46 * rgb[crease]
    result[outline] = dark[outline]
    return rp.byte(result)


def daylight(p, base, mat, lines, lights):
    # A high sun from the upper left. Sample visibility through the same BVH as AO.
    key = rp.unit(np.array([-0.755, -0.212, 1.13], np.float32))
    nl = np.maximum(0, rp.dot(p.n, key))
    sun = p.visibility(key, 5.82, p.live & (nl > 0))
    strength = (0.151 + 0.849 * sun) * nl
    ambient = [0.773, 0.782, 0.891] + strength[..., None] * [0.473, 0.43, 0.286]
    rgb = (base * ambient + [6, 6, 10]) * (0.681 + 0.319 * p.ao[..., None])
    shade = p.is_kind("meadow floor runner") & ~sun
    rgb[shade] *= [0.845, 0.898, 0.957]
    pane = p.is_mat("pane")
    rgb[pane] = base[pane]
    rgb += rp.d.blur(pane[..., None] * np.array([255.0, 193.0, 87.0]), 5) * 0.185
    for pos in [(0.373, -1.312, 1.16), (3.744, -0.405, 1.19), (1.764, -2.137, 1.54)]:
        rgb += lamp_response(p, base, pos, 1.179, 0.432, (1, 0.63, 0.238))
    x, y, z = np.moveaxis(p.pos, -1, 0)
    pit = p.is_kind("stairs_down cave")
    falloff = np.clip(-z * 1.98, 0, 0.876)
    rgb[pit] = mix(rgb[pit], color("0d1126"), falloff[pit])
    rgb[p.is_kind("cave") & p.is_mat("black")] = color("101328")
    haze = np.exp(-(((x - 10.473) / 0.548) ** 2) - ((y + 3.095) / 0.273) ** 2)
    rgb[pit] += haze[pit, None] * [14, 29, 32]
    for pos in [(9.381, -1.492, 0.451), (9.442, -0.766, 1.341)]:
        rgb += lamp_response(p, base, pos, 0.848, 0.332, (0.106, 0.847, 1))
    for name in ("pane", "spray foam", "fire hot ember"):
        select = p.is_mat(name)
        rgb[select] = base[select]
    rgb[p.plant] = base[p.plant]
    # Restrict animated radiance to a bounded receiver set, distinct from the R8 IDs.
    responses = {}
    for owner, (center, radius, power) in lights.items():
        u, v = p.project(center)
        r2 = (p.cols - u) ** 2 + (p.rows - v) ** 2
        response = lamp_response(p, base, center, radius, power, (1, 0.506, 0.152))
        response += np.exp(-r2[..., None] / (12.1 * radius) ** 2) * [53, 23, 4]
        valid = (r2 < 51**2) & (mat == 0) & ~lines[0] & ~lines[1] & ~p.plant
        loc = np.where(valid & (response.max(axis=2) > 0.68))
        responses[owner] = (loc, response[loc])
        rgb[loc] += response[loc]
    rgb = np.minimum(rgb, 220) + 38 * (1 - np.exp(-np.maximum(0, rgb - 220) / 38))
    for loc, flux in responses.values():
        flux *= np.clip((258 - rgb[loc]) / 38, 0, 1)
    # A few fixed glimmers in the spray, outside moving water and outlines.
    for u, v in [(531, 203), (555, 218), (571, 197), (529, 261), (593, 219), (565, 237), (583, 189)]:
        if mat[v, u] or lines[0][v, u]:
            continue
        r2 = (p.cols - u) ** 2 + (p.rows - v) ** 2
        rgb += np.exp(-r2[..., None] / 14) * [28, 49, 29]
        rgb[v, u] = [246, 255, 211]
    return rp.byte(rgb), responses


@dataclass
class Bake:
    plate: rp.Plate
    lines: tuple
    mat: np.ndarray
    base: np.ndarray
    lit: np.ndarray
    lights: dict


def bake():
    geo = Hillside()
    geo.build()
    p = rp.Plate(geo)
    p.group = np.asarray(geo.groups)[p.part]
    p.warm = p.is_mat(
        "sand honey ochre wood nut oak lightwood leather clay pane wine red paper iron"
    )
    for pos, uv in [
        ((0, 0, 0), (290, 117)),
        ((5.12, -3, 0), (361, 254)),
        ((9.487, -1.739, 0.45), (551, 288)),
    ]:
        if p.project(pos) != uv:
            raise ValueError(f"Projection mismatch at {pos}")
    if not p.live.all() or not np.isfinite(p.depth).all() or np.ptp(p.ao) < 0.1:
        raise ValueError("Terrain, visibility or AO incomplete")
    lines = strokes(p)
    outline = lines[0]
    print(
        "Outline, 2x2, isolated, top rims",
        outline.sum(),
        blocks(outline).sum(),
        isolated(outline).sum(),
        lines[2].sum(),
        flush=True,
    )
    if blocks(outline).any() or isolated(outline).any():
        raise ValueError("Broken outline")
    mat = fx.material_ids(p, lines)
    mat[p.is_kind("lightbox") & ~outline & ~lines[1]] = fx.FIRE
    if np.any(mat[outline | lines[1]]):
        raise ValueError("Animated ink")
    print("Material counts", np.bincount(mat.ravel()), flush=True)
    base = albedo(p, lines)
    lit, lights = daylight(p, base, mat, lines, geo.lights)
    return Bake(p, lines, mat, ink(base, lines), lit, lights)
