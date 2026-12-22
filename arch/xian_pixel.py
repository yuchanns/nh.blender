"""Single-sample daylight bake. xian_fx.py writes the stills and both movies."""

from dataclasses import dataclass

import numpy as np

import render_fx as fx
import render_pixel as rp
from xian_build import Terraces, d
from xian_sky import Sky, color, mix

CLOUD = 4
PALETTE = {
    "sand": "6a939c 92bba5 b6dbbd",
    "honey": "709994 91bea9 bddfba",
    "paver": "577e93 8dbab3 abd5ba",
    "blue": "6083a2 80acbc a4d7d5",
    "slate": "576d90 779cae 9fc2cb",
    "slate2": "5b7998 87aeb9 b0d0cf",
    "edge": "6c8ea4 9ac5c1 b7dfd4",
    "lime": "82a5a8 c1ddcc fff8da",
    "ivory": "a19fb2 f3debc fff9dc",
    "deep": "36466a 526982 85a1a3",
    "mortar": "445578 69889a 94b3b1",
    "rock": "334465 527886 76a6a1",
    "basalt": "2c375b 495a77 748794",
    "book": "183256 235576 348496",
    "jade": "15405a 11626c 209286",
    "patina": "236273 33a597 80dfba",
    "bronze": "322b3e 744135 b6783b",
    "brass": "91462f e08228 ffc458",
    "gold": "ca6528 ffb529 fff195",
    "nut": "6b2937 a33b2b de6940",
    "wood": "55253a 863032 b64c32",
    "red": "a02239 e33a31 ff7141",
    "velvet": "8d1c3c c12939 e54539",
    "wine": "63183a 9f2037 b63042",
    "paper": "e3a570 fdd492 fff0b9",
    "ruby": "b52c61 f85877 ffa6a4",
    "water": "0a789d 18c3cb 6bf8f2",
    "spray": "37c2db 81f6f4 c2ffff",
}
DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
NEIGHBORS = rp.CARDINAL + DIAGONAL


def blocks(mask):
    return mask & rp.shift(mask, (0, 1)) & rp.shift(mask, (1, 0)) & rp.shift(mask, (1, 1))


def removable(mask, y, x):
    # Test the eight-neighbor ring after removing a candidate junction pixel.
    ring = {(a, b) for a, b in NEIGHBORS if mask[y + a, x + b]}
    queue = [ring.pop()]
    while queue:
        a, b = queue.pop()
        links = ring.intersection((a + dy, b + dx) for dy, dx in NEIGHBORS)
        queue.extend(links)
        ring -= links
    return not ring


def strokes(p):
    outline, crease, rim, warm = rp.linework(p)
    bluff = p.is_kind("bluff")
    for delta in rp.CARDINAL:
        outline &= ~(
            bluff & rp.shift(bluff, delta) & (abs(p.depth - rp.shift(p.depth, delta)) < 0.35)
        )
    # Let the foot of the mountain dissolve into the low cloud bank.
    skirt = bluff & (p.pos[:, :, 2] < -1.06)
    fog = skirt | p.is_kind("vapor")
    for delta in rp.CARDINAL:
        fog |= ~p.live & rp.shift(skirt | p.is_kind("vapor"), delta)
    outline &= ~fog
    for y, x in zip(*np.where(blocks(outline))):
        candidates = [(y + a, x + b) for a, b in [(0, 0), (-1, 0), (0, -1), (-1, -1)]]
        if not all(outline[pt] for pt in candidates):
            continue
        for pt in candidates:
            if removable(outline, *pt):
                outline[pt] = False
                break
    connected = np.logical_or.reduce([rp.shift(outline, v) for v in NEIGHBORS])
    outline &= connected
    crease &= ~outline & ~fog
    rim &= ~outline & ~crease & ~bluff
    return outline, crease, rim, warm


def gilt_carpet(p, base):
    # Work on a 2:1 diamond in native pixels, including the four ruyi scrolls.
    cx, cy = p.project((2.75, -2.8, 0.042))
    x, y = p.cols - cx, p.rows - cy
    m = p.is_kind("runner")
    r = abs(x) + abs(2 * y)
    base[m & (r > 78)] = color("932034")
    base[m & ((r == 86) | (r == 80) | (r == 79))] = color("ffb53e")
    base[m & (r >= 82) & (r <= 84) & ((x % 8) < 3)] = color("ed633a")
    for dx, dy, s in [(0, 0, 1.14), (-48, 0, 0.54), (48, 0, 0.54), (0, -25, 0.58), (0, 25, 0.58)]:
        u = (x - dx) / s
        v = 2 * (y - dy) / s
        cloud = np.minimum.reduce(
            [np.hypot(u + 14, v) - 10, np.hypot(u, v + 6) - 15, np.hypot(u - 15, v - 1) - 9]
        )
        shape = ((cloud < 0) & (v <= 7)) | ((abs(u) < 27) & (abs(v - 7) < 2))
        edge = shape & ~np.logical_and.reduce([rp.shift(shape, q) for q in rp.CARDINAL])
        spiral = (abs(np.hypot(u, v + 6) - 7) < 1.6) & ((u > -4) | (v < -6))
        base[m & shape] = color("ed713c")
        base[m & (edge | spiral)] = color("ffd672")


def sigils(p, base):
    seal = p.is_kind("seal")
    portal = p.is_kind("portal") & p.is_mat("jade patina")
    luminous = np.zeros_like(p.live)
    for mask, center, rad, ink, trap in [
        (seal, d.TRAP, 20, "ffba39", True),
        (portal, d.STAIRS, 30, "87fffc", False),
    ]:
        x, y = p.project((center[0], -center[1], 0.043))
        u, v = p.cols - x, (p.rows - y) * 2
        r = np.hypot(u, v)
        angle = np.arctan2(v, u)
        if trap:
            # Interlocking squares and a central fire talisman.
            a = np.maximum(abs(u), abs(v))
            b = (abs(u) + abs(v)) * 0.707
            motif = (abs(a - 11) < 1) | (abs(b - 11) < 1) | (abs(r - 18) < 0.91)
            motif |= ((abs(u) <= 1) & (abs(v) < 8)) | ((abs(u) < 5) & ((v == -4) | (v == 2)))
        else:
            petals = (0.58 + 0.123 * np.cos(8 * angle)) * rad
            motif = (abs(r - rad) < 1.1) | (abs(r - rad + 6) < 0.98) | (abs(r - petals) < 1.13)
            motif |= (r < 5) | ((r < 15) & (abs(np.sin(angle * 4)) < 0.18))
            motif |= (abs(r - rad + 3) < 2.8) & (np.cos(16 * angle) > 0.52)
        base[mask] = color("ac2339" if trap else "106a83")
        base[mask & motif] = color(ink)
        luminous |= mask & motif
    return luminous


def albedo(p, lines):
    _, _, rim, _ = lines
    ramps = rp.RAMP.copy()
    for name, values in PALETTE.items():
        ramps[rp.INDEX[name]] = [color(c) for c in values.split()]
    normal = p.n
    nz = normal[:, :, 2]
    band = np.digitize(
        rp.dot(normal, rp.unit(np.array([0.54, -0.27, 0.95]))) + 0.38 * (p.ao - 0.77), [0.08, 0.68]
    )
    tiles = p.is_kind("floor") & (nz > 0.85)
    band[tiles | p.is_mat(rp.LIGHT + " pane sky paper")] = 2
    band[p.is_mat("water spray")] = 1
    base = ramps[p.mat, band]
    seam = np.zeros_like(tiles)
    for delta in rp.CARDINAL:
        seam |= tiles & rp.shift(tiles, delta) & (p.part > rp.shift(p.part, delta))
    base[rp.thin(seam)] *= [0.71, 0.81, 0.83]
    gilt_carpet(p, base)
    luminous = sigils(p, base)
    # Keep v2's connected, three-tone foliage and primitive-anchored highlights.
    details = rp.paint(p, lines)
    for old, new in [("185449", "124b50"), ("398944", "19845f"), ("96ce49", "88cc56")]:
        base[p.plant & (details[:, :, 0] == color(old)[0])] = color(new)
    shiny = np.all(details == [255, 255, 224], axis=2) & ~p.plant
    base[shiny] = details[shiny]
    base[rim] = base[rim] * 1.13 + [21, 17, 11]
    return rp.byte(base), luminous


def ink(rgb, lines):
    outline, crease, _, warm = lines
    dark = np.where(warm[..., None], color("3b2033"), color("20314b"))
    result = rgb.copy()
    result[crease] = 0.48 * dark[crease] + 0.52 * rgb[crease]
    result[outline] = dark[outline]
    return rp.byte(result)


def lamp_response(p, base, center, radius, strength, tint):
    v = np.asarray(center, np.float32) - p.pos
    distance = np.maximum(0.001, np.linalg.norm(v, axis=2))
    direction = v / distance[..., None]
    cosine = np.maximum(0, rp.dot(p.n, direction))
    mask = p.live & (distance < radius * 2.3)
    visible = p.visibility(direction, distance - 0.025, mask & (cosine > 0))
    att = np.maximum(0, 1 - (distance / (radius * 2.3)) ** 2) ** 2 / (1 + (distance / radius) ** 2)
    flux = (0.23 + cosine * (0.21 + 0.79 * visible)) * strength * att * (0.6 + 0.4 * p.ao)
    return (base * 0.52 + 49) * flux[..., None] * tint


def sunlight(p, rgb):
    # In-scattered light between pine boughs, clipped at the paving and eave.
    u, v = p.project((9.71, -0.29, 1.64))
    dy = p.rows - v + 13
    dx = (p.cols - u + dy * 0.84) / (1 + np.clip(dy / 210, 0, 1))
    beam = np.zeros_like(dx)
    for center, width, strength in [
        (9, 2.4, 0.46),
        (0, 5.2, 0.39),
        (-13, 1.2, 0.52),
        (-19, 2.2, 0.22),
    ]:
        beam += strength * (abs(dx - center) < width)
    fade = np.clip(dy / 24, 0, 1) * np.clip((119 - dy) / 29, 0, 1)
    weight = (beam + 0.19 * np.exp(-((dx / 19) ** 2))) * fade
    weight *= p.live & ~p.is_kind("roof altar portal") & ~p.plant
    rgb[:] = rp.byte(mix(rgb, color("fff3a9"), weight))
    for x, y in [(11, 29), (-17, 63), (2, 47), (-8, 40), (0, 15), (-6, 83), (14, 55)]:
        rgb[v + y - 13, u + x - round(0.84 * y)] = [255, 255, 214]


def daylight(p, lines, base, luminous, material, sky):
    rgb = base.astype(np.float32)
    key = rp.unit(np.array([0.36, 0.59, 1], np.float32))
    nl = np.maximum(rp.dot(p.n, key), 0)
    direct = p.visibility(key, 4.3, p.live & (nl > 0))
    light = nl * (0.12 + 0.88 * direct)
    ambient = [0.78, 0.82, 0.93] + light[..., None] * [0.39, 0.32, 0.163]
    rgb = (rgb * ambient + [9, 5, 11]) * (0.64 + 0.36 * p.ao[..., None])
    shade = p.is_kind("floor runner") & ~direct
    rgb[shade] *= [0.86, 0.897, 0.974]
    rgb[p.plant] = base[p.plant]
    rgb[p.is_mat("pane paper")] = (
        0.22 * rgb[p.is_mat("pane paper")] + 0.78 * base[p.is_mat("pane paper")]
    )
    rgb[p.is_kind("plum") & p.is_mat("ruby red")] += [33, 9, 22]

    for lamp in [
        ((2.21, -0.50, 0.87), 0.74, 0.44, (1, 0.66, 0.32)),
        ((3.55, -3.23, 0.63), 0.59, 0.67, (1, 0.58, 0.13)),
        ((7, -3.3, 0.18), 0.53, 0.51, (1, 0.22, 0.018)),
        ((10.18, -3.17, 0.17), 0.68, 0.54, (0.09, 0.91, 1)),
        ((9.487, -1.739, 0.73), 0.79, 0.48, (0.0, 0.81, 0.98)),
    ]:
        rgb += lamp_response(p, base, *lamp)

    # Save the direct and penumbra response for every practical in the fire pass.
    lamps = {}
    for i in (fx.BOWL, fx.TORCH_L, fx.TORCH_R, fx.ALTAR, fx.LOWER_L, fx.LOWER_R):
        center, radius, power, tint = fx.LAMPS[i]
        response = lamp_response(p, base, center, radius, power * 0.86, tint)
        x, y = p.project(center)
        r2 = (p.cols - x) ** 2 + (p.rows - y) ** 2
        response += np.exp(-r2[..., None] / (0.34 * radius * p.pitch) ** 2) * [69, 32, 4]
        where = np.where((r2 < 54**2) & p.live & (material == 0) & ~lines[0])
        rgb[where] += response[where]
        lamps[i] = (where, response[where])

    source = np.zeros_like(rgb)
    source[luminous] = base[luminous]
    source[p.is_mat("pane")] = [255, 202, 86]
    source[p.is_mat(rp.GLASS)] = base[p.is_mat(rp.GLASS)] * 0.29
    glow = d.blur(source, 2) * 0.44 + d.blur(source, 8) * 0.68
    rgb += glow * np.maximum(0.16, 1 - rgb / 315)
    shafts = rp.moonbeam(p) * [1.96, 0.74, 0.3]
    shafts[p.is_kind("fountain plant pine")] *= 0.32
    rgb += shafts
    bronze = p.is_kind("furnace") & p.is_mat("bronze jade")
    rgb[bronze] = rgb[bronze] * 0.48 + base[bronze] * 0.52
    rgb = np.minimum(rgb, 214) + 44 * (1 - np.exp(-np.maximum(0, rgb - 214) / 44))
    for where, response in lamps.values():
        response *= np.clip((258 - rgb[where]) / 44, 0, 1)
        response[bronze[where]] *= 0.48
    rgb[luminous] = base[luminous]
    rings = p.is_kind("seal portal") & ~luminous & p.is_mat("velvet wine jade patina")
    rgb[rings] = 0.67 * base[rings] + 0.33 * rgb[rings]
    rgb[p.is_mat("water spray foam")] = base[p.is_mat("water spray foam")]
    rgb[p.plant] = base[p.plant]
    rgb = rp.motes(p, rp.byte(rgb), lines)
    sunlight(p, rgb)
    # Aerial perspective is constant on the mountain geometry.
    z = p.pos[:, :, 2]
    fade = np.clip((-z - 0.44) / 1.87, 0, 1) ** 1.27
    foot = p.is_kind("bluff") | (p.plant & (z < -0.37))
    rgb[foot] = rp.byte(mix(rgb, sky.astype(float), fade)[foot])
    for m, c in [("sky", "fff9ea"), ("glint", "ecffff")]:
        rgb[p.is_mat(m)] = color(c)
    rgb[~p.live] = sky[~p.live]
    return rgb, lamps


@dataclass
class Bake:
    plate: rp.Plate
    lines: tuple
    mat: np.ndarray
    base: np.ndarray
    lit: np.ndarray
    lamps: dict
    sky: Sky


def bake():
    geo = Terraces()
    geo.build()
    p = rp.Plate(geo)
    anchors = {(0, 0, 0): (290, 117), (5.12, -3, 0): (361, 254), (9.487, -1.739, 0.45): (551, 288)}
    if any(p.project(world) != pixel for world, pixel in anchors.items()):
        raise ValueError("Camera no longer matches the original plate")
    lines = strokes(p)
    sky = Sky()
    background, sea = sky.frame(0)
    mat = fx.material_ids(p, lines)
    mat[sea & ~p.live & ~lines[0] & ~lines[1]] = CLOUD
    base, luminous = albedo(p, lines)
    base[~p.live] = background[~p.live]
    lit, lamps = daylight(p, lines, base, luminous, mat, background)
    base = ink(base, lines)
    outline = lines[0]
    adjacent = np.logical_or.reduce([rp.shift(outline, v) for v in NEIGHBORS])
    print(
        "Outline, blocks, isolated",
        outline.sum(),
        blocks(outline).sum(),
        (outline & ~adjacent).sum(),
        flush=True,
    )
    print("Material IDs 0-4", np.bincount(mat.ravel()), flush=True)
    if blocks(outline).any() or (outline & ~adjacent).any():
        raise ValueError("Broken outline")
    if not np.isfinite(p.depth).all() or np.ptp(p.ao) < 0.1 or not luminous.any():
        raise ValueError("Invalid lighting inputs")
    if np.any(mat[outline | lines[1]]) or np.any((mat == CLOUD) & p.live):
        raise ValueError("FX leaked into ink or terrain")
    return Bake(p, lines, mat, base, lit, lamps, sky)
