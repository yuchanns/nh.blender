"""Stream banks, rock ledges, spring and vegetation. All heights are world-space."""

from math import cos, pi, sin, tau
from random import Random

import numpy as np

import render_pixel as rp
from xian2_build import FLOW, SPRING, at, blob, box, cyl, d, grid, lathe, pipe

rng = Random(3901)
rand = rng.uniform
pick = rng.choice
WATER = -1.046


def river(y):
    mid = FLOW - 0.9 * max(0, -y - 2.4) + 0.61 * sin(max(0, y - 4.6) * 1.11)
    width = 1.31 + 0.31 * sin(y * 1.23) + 0.39 * cos(y * 0.471)
    if 0 < y < 4.65:
        return FLOW, 1.288
    return mid, max(1.32, width + 0.52)


def bank(y, side):
    mid, width = river(y)
    return mid + side * (width + 0.081 * sin(y * 3.01 + side) + 0.092 * cos(y * 5.2))


def ground(x, y):
    # The path out of the cottage climbs to a shelf on the western slope.
    z = -0.308 + 0.076 * sin(2.01 * x + 0.57 * y) + 0.093 * cos(1.76 * y - 0.501 * x)
    z += min(1.148, max(0, -x * 1.62 + 0.037))
    z += min(0.658, max(0, -y * 0.361 - 0.327))
    z -= min(0.344, max(0, 0.143 * (y - 5.23)))
    if 9.06 < x < 11.21 and 2.04 < y < 4.06:
        return -1.18
    return z


def banks(g):
    # Vertex rows share the river parameter. Both shores extend below the surface.
    ys = np.linspace(-17, 23, 161)
    with g.assembly("meadow"):
        for side in (-1, 1):
            verts, faces = [], []
            n = 42
            for k, y in enumerate(ys):
                x = bank(y, side)
                for j in range(n):
                    dist = (-0.258, 0, 0.206)[j] if j < 3 else 0.206 + (j - 2) * 0.595
                    a = x + side * dist
                    z = (WATER - 0.32, WATER + 0.01)[j] if j < 2 else ground(a, y)
                    verts.append((a, -y, z))
                    if k and j:
                        i = len(verts) - 1
                        faces.extend([(i - n - 1, i - n, i), (i - n - 1, i, i - 1)])
            d.mesh("silhouette", verts, faces)
    with g.assembly("fountain"):
        box("water", 3, 0, WATER - 0.021, 48, 51, 0.042)


def crag(x, y, z, w, b, h, m="rock"):
    """Broken, offset courses on a tapered granite face."""
    n = 7
    phase = rand(0, tau)
    outline = [
        (cos(phase + i * tau / n) * rand(0.82, 1.21), sin(phase + i * tau / n) * rand(0.86, 1.11))
        for i in range(n)
    ]
    verts = []
    for size, level, shift in [
        (1.092, -0.28, 0),
        (1, 0.54, 0.017),
        (0.747, 0.927, 0.113),
        (0.46, 1, 0.15),
    ]:
        for u, v in outline:
            verts.append(
                (x + w * (size * u + shift), -y + b * v * size, z + h * (level + rand(-0.073, 0.07)))
            )
    faces = d.ring_faces(n, 4) + [tuple(range(3 * n, 4 * n))]
    d.mesh(m, verts, faces)


def tuft(x, y, z, s):
    with at(x, -y, z, pi / 4, scale=s):
        for i in (-2, -1, 0, 1, 2):
            a = i * 0.116
            h = rand(0.34, 0.75)
            d.ribbon(
                pick(("fern", "leaf", "moss")),
                [(a * 0.61, 0, 0), (a, 0, h * 0.64), (a * 1.79 + 0.106, rand(-0.12, 0.15), h)],
                [0.046, 0.089, 0],
                (1, 0, 0),
                (0, -0.18, 0.18),
                "Foliage",
            )


def foliage(x, y, z, w, b, h, m="moss"):
    blob("shadow", x, y, z, w * 0.94, b, h * 0.83, 0.052, 2)
    for i in range(11):
        a = tau * i / 11
        u, v = w * 0.748 * cos(a), b * 0.744 * sin(a)
        blob(
            m if i % 3 else "fir",
            x + u,
            y + v,
            z + rand(0.052, 0.387) * h,
            w * rand(0.371, 0.483),
            b * rand(0.35, 0.551),
            h * rand(0.524, 0.968),
            0.146,
            2,
        )
    for i in range(5):
        a = tau * i / 5
        blob(
            "moss" if i % 2 else m,
            x + 0.37 * w * cos(a),
            y + 0.38 * b * sin(a),
            z + h * 0.753,
            w * 0.502,
            b * 0.577,
            h * rand(0.519, 0.763),
            0.158,
            2,
        )


def pine(g, x, y, z, s, reverse=False):
    with g.assembly("pine"), grid(x, y, z, pi / 4 + pi * reverse, s):
        trunk = [
            (0, 0, 0),
            (-0.162, 0.046, 0.461),
            (-0.097, 0.05, 1.177),
            (0.19, 0, 1.578),
            (0.07, 0.133, 1.971),
            (-0.224, 0.11, 2.183),
            (-0.064, 0.14, 2.524),
        ]
        pipe("wood", trunk, [0.207, 0.149, 0.139, 0.1, 0.086, 0.052, 0.031], n=9)
        for i in range(5):
            a = i * tau / 5
            pipe(
                "wood",
                [
                    trunk[1],
                    (0.241 * cos(a), 0.231 * sin(a), 0.106),
                    (0.485 * cos(a), 0.41 * sin(a), 0.023),
                ],
                [0.112, 0.081, 0.022],
            )
        for j, dx, h, r in [
            (2, -1.068, 1.343, 0.562),
            (3, 0.922, 1.611, 0.482),
            (4, 0.623, 2.189, 0.626),
            (5, -0.786, 2.082, 0.499),
            (6, -0.334, 2.683, 0.687),
        ]:
            v = rand(-0.241, 0.267)
            joint = (dx * 0.744, v + 0.109, h - 0.184)
            pipe(
                "wood",
                [trunk[j], (dx * 0.44, v, h - 0.238), joint, (dx, v, h)],
                [0.077, 0.067, 0.047, 0.018],
            )
            foliage(dx, v, h, r, r * 0.524, r * 0.294, "fir")
            offset = -0.411 if dx < 0 else 0.411
            pipe(
                "wood",
                [
                    joint,
                    (dx + offset * 0.75, v - 0.243, h - 0.311),
                    (dx + offset, v - 0.264, h - 0.187),
                ],
                [0.042, 0.027, 0.01],
            )
            foliage(dx + offset, v - 0.264, h - 0.187, r * 0.559, r * 0.423, r * 0.212, "fir")


def maple(g, x, y, z, s):
    with g.assembly("maple"), grid(x, y, z, pi / 4, s):
        trunk = [(0, 0, 0), (-0.17, 0, 0.55), (-0.09, 0, 1.063), (0.19, 0, 1.495), (0.22, 0, 2.194)]
        pipe("wood", trunk, [0.181, 0.157, 0.122, 0.095, 0.041])
        for i, dx, v, h, r in [
            (1, -0.927, 0.03, 1.313, 0.529),
            (2, 0.862, 0.06, 1.559, 0.569),
            (2, -0.623, 0.28, 2.015, 0.582),
            (3, 0.702, 0.39, 2.073, 0.551),
            (4, 0.021, 0.18, 2.555, 0.667),
            (3, 0.131, -0.513, 1.974, 0.47),
        ]:
            pipe(
                "wood",
                [trunk[i], (dx * 0.81, v * 0.55, h - 0.429), (dx, v, h)],
                [0.087, 0.063, 0.023],
            )
            foliage(dx, v, h, r, r * 0.857, r * 0.633)
            for k in range(7):
                a = k * tau / 7
                rp.moss(
                    dx + r * cos(a),
                    v + r * 0.63 * sin(a),
                    h + rand(-0.25, 0.161),
                    0.201,
                    0.146,
                    0.133,
                )


def bamboo(g, x, y, s):
    with g.assembly("bamboo"):
        for i in range(8):
            a, b = x + rand(-0.54, 0.525), y + rand(-0.381, 0.41)
            with grid(
                a, b, ground(a, b) - 0.164, pi / 4, rand(0.718, 1.13) * s, roll=rand(-0.188, 0.195)
            ):
                cyl("jade", 0, 0, 1.187, 0.036, 2.374, 8)
                for j in range(1, 8):
                    z = j * 0.334
                    cyl("sunleaf", 0, 0, z, 0.043, 0.035, 8)
                    if j > 3:
                        dx = rand(0.213, 0.373) * (-1) ** j
                        pipe("fir", [(0, 0, z), (dx, 0, z + 0.223)], 0.017)
                        for k in range(5):
                            u, v = rand(-0.327, 0.332), rand(-0.139, 0.141)
                            d.ribbon(
                                pick(("leaf", "moss", "fern")),
                                [
                                    (dx, 0, z + 0.223),
                                    (dx + u * 0.51, v, z + 0.19),
                                    (dx + u, v * 1.3, z + rand(-0.183, 0.183)),
                                ],
                                [0.013, 0.063, 0],
                                (0.39, 0.41, 0.99),
                                (0, -0.2, 0.3),
                                "Foliage",
                            )


def lantern(g, x, y, z, s=1):
    with g.assembly("stone_lamp"), grid(x, y, z, scale=s):
        box("slate", 0, 0, 0.074, 0.514, 0.51, 0.148)
        lathe("mortar", 0, 0, 0.138, [(0.231, 0), (0.122, 0.163), (0.091, 0.453), (0.197, 0.546)], 8)
        box("edge", 0, 0, 0.715, 0.421, 0.438, 0.086)
        box("paper", 0, 0, 0.887, 0.281, 0.28, 0.268)
        for i in (-1, 1):
            for j in (-1, 1):
                box("rock", i * 0.154, j * 0.154, 0.884, 0.053, 0.053, 0.289)
        with at(0, 0, 1.028, pi / 4):
            lathe("deep", 0, 0, 0, [(0.442, 0), (0.417, 0.062), (0.248, 0.101), (0.09, 0.219)], 4)
        blob("mortar", 0, 0, 1.291, 0.085, 0.085, 0.125, level=2)


def pool(g):
    with g.assembly("cliffs"):
        for x, h, w in [
            (8.171, 1.422, 0.665),
            (8.837, 2.066, 0.599),
            (9.513, 2.535, 0.762),
            (10.149, 2.065, 0.664),
            (10.814, 1.641, 0.55),
            (11.348, 1.337, 0.502),
        ]:
            crag(x, -0.344, -0.291, w, 0.731, h + 0.247, "rock")
            rp.moss(x, -0.011, h - 0.084, 0.458, 0.344, 0.179)
            if x != 9.513:
                rp.drape(x, -0.206, h - 0.18, rand(0.553, 1.311), 0.214)
        for x, y, w, h in [
            (8.133, 0.337, 0.515, 1.083),
            (8.367, 0.915, 0.431, 0.742),
            (9.069, 0.386, 0.342, 1.716),
            (9.912, 0.344, 0.375, 1.36),
            (11.19, 0.29, 0.339, 0.683),
        ]:
            crag(x, y, -0.007, w, 0.333, h, "mortar")
            rp.moss(x, -y, h, 0.277, 0.235, 0.166)
    with grid(*SPRING), g.assembly("fountain"):
        cyl("water", 0, 0, 0.113, 0.847, 0.222, 32)
        for i in range(16):
            a = tau * i / 16
            with at(0, 0, 0, a):
                box(
                    pick(("edge", "blue", "slate2")),
                    0,
                    -0.824,
                    0.132,
                    0.338,
                    0.136,
                    rand(0.26, 0.311),
                )
                if i in (9, 10, 11, 12, 14):
                    rp.moss(0, -0.836, 0.281, 0.139, 0.126, 0.052)
        for x, y, r in [
            (-0.49, -0.173, 0.164),
            (-0.303, -0.493, 0.137),
            (0.348, -0.362, 0.153),
            (0.584, 0.027, 0.132),
            (0.371, 0.266, 0.084),
        ]:
            with at(x, y, 0.229, rand(0, tau)), g.assembly("lotus"):
                d.prism(
                    "leaf",
                    [(0, 0)] + [(r * cos(t), r * sin(t)) for t in np.linspace(0.58, tau, 14)],
                    0,
                    0.02,
                )
        with g.assembly("lotus"), at(-0.455, -0.155, 0.255):
            for j in range(7):
                a = j * tau / 7
                blob("ruby", 0.067 * cos(a), 0.067 * sin(a), 0.052, 0.057, 0.048, 0.072, level=2)
            blob("paper", 0, 0, 0.105, 0.049)
    with g.assembly("fountain"):
        for i in range(9):
            x = 9.431 + 0.066 * (i - 4)
            top = 2.643 - 0.016 * abs(i - 4)
            offset = rand(-0.057, 0.056)
            path = [
                (x, 0.151, top - 0.036),
                (x, -0.316, top),
                (x, -0.546, top - 0.136),
                (x, -0.712 + offset, top - 0.521),
                (x, -0.879 + offset, 1.274),
                (x, -1.012 + offset, 0.681),
                (x + offset, -1.237 + offset, 0.232),
            ]
            pipe("foam" if i in (0, 2, 7) else "spray", path, 0.059, n=8)
        for i in range(17):
            blob(
                "foam",
                rand(9.154, 9.73),
                rand(-1.411, -1.108),
                rand(0.23, 0.315),
                0.085,
                0.092,
                rand(0.058, 0.126),
                level=2,
            )


def shore(g):
    for side in (-1, 1):
        for y in np.arange(-8.6, 12.51, 0.414):
            if 1.93 < y < 4.484:
                continue
            x = bank(y, side)
            with g.assembly("shore"):
                r = rand(0.203, 0.469)
                z = ground(x + 0.27 * side, y)
                h = max(0.23, z - WATER + rand(-0.079, 0.293))
                crag(
                    x,
                    y,
                    WATER - 0.089,
                    r,
                    r * rand(0.81, 1.576),
                    h,
                    pick(("rock", "mortar", "rock")),
                )
                if rand(0, 1) < 0.58:
                    rp.moss(x, -y, WATER + h - 0.107, r * 0.81, r * 0.701, rand(0.098, 0.174))
                if rand(0, 1) < 0.412:
                    blob(
                        "mortar",
                        x - side * 0.421,
                        -y,
                        WATER + 0.033,
                        r * 0.683,
                        r * 0.571,
                        r * 0.601,
                        0.092,
                        1,
                    )
    for x, y in [
        (5.94, 6.419),
        (6.26, 6.193),
        (6.847, 6.167),
        (7.44, 5.941),
        (7.893, 5.966),
        (8.331, 5.72),
        (5.118, -2.418),
        (6.354, -1.333),
    ]:
        with g.assembly("shore"):
            crag(
                x,
                y,
                WATER - 0.097,
                rand(0.202, 0.344),
                rand(0.187, 0.301),
                rand(0.194, 0.277),
                "slate",
            )
    with g.assembly("trail"):
        for i in range(12):
            x, y = -0.704 - 0.363 * i, 4.419 + 0.32 * sin(i * 0.839)
            z = ground(x, y)
            blob("paver", x, -y, z + 0.011, 0.303, 0.373, 0.123, 0.109, 1)
    lantern(g, -0.981, 3.549, ground(-0.981, 3.549), 0.784)
    lantern(g, 8.388, 2.173, 0, 0.82)
    lantern(g, 8.956, 5.286, ground(8.956, 5.286), 0.883)


def woodland(g):
    for x, y, s, flip in [
        (-1.481, 5.859, 1.244, False),
        (-3.441, 2.83, 1.06, True),
        (3.162, 9.581, 1.133, True),
        (6.181, 12.87, 1.003, False),
        (3.814, -2.011, 1.147, False),
        (1.244, -4.41, 1.134, True),
        (7.591, -2.84, 1.342, True),
        (9.771, -4.199, 1.445, False),
        (15.961, 2.739, 1.186, True),
        (15.59, 6.74, 0.936, False),
        (12.578, 8.976, 0.958, False),
    ]:
        pine(g, x, y, ground(x, y), s, flip)
    maple(g, 12.392, -0.591, ground(12.392, -0.591), 1.216)
    for x, y, s in [
        (-1.673, 1.933, 0.933),
        (2.467, -1.46, 0.794),
        (5.951, -4.235, 1.091),
        (7.958, -0.723, 1.016),
        (11.297, -1.694, 1.026),
        (13.324, 0.037, 1.036),
        (1.492, 7.781, 1.059),
        (4.746, 8.796, 0.646),
        (9.961, 8.186, 1.015),
    ]:
        bamboo(g, x, y, s)
    for x, y, s in [
        (-2.7, 3.1, 1.1),
        (-1.833, 1.5, 1.372),
        (-1.208, -0.48, 0.591),
        (0.938, -1.114, 0.851),
        (3.05, -2.251, 0.85),
        (3.6, -1.337, 0.48),
        (3.965, -6.581, 1.583),
        (6.624, -5.551, 1.66),
        (8.351, -3.1, 1.25),
        (10.156, -3.547, 1.019),
        (11.171, -1.592, 1.266),
        (13.623, -0.16, 1.27),
        (13.09, 1.156, 0.737),
        (14.464, 2.14, 0.792),
        (15.828, 3.147, 1.101),
        (-0.901, 5.524, 0.494),
        (0.31, 6.888, 0.699),
        (2.936, 9, 0.914),
        (3.829, 6.349, 0.494),
        (5.563, 9.006, 0.671),
        (10.736, 6.315, 0.571),
        (11.727, 8.891, 1.366),
        (13.341, 6.87, 0.823),
        (14.384, 5.844, 0.699),
    ]:
        with g.assembly("cliffs"):
            for j in range(4):
                a = x + s * (j - 1.5) * 0.513
                b = y + rand(-0.391, 0.366)
                z = ground(a, b)
                w = s * rand(0.344, 0.779)
                h = w * rand(0.826, 1.85)
                crag(a, b, z - 0.127, w, w * 0.821, h, pick(("rock", "rock", "mortar")))
                if j % 3:
                    rp.moss(a, -b, z + h - 0.116, w * 0.74, w * 0.624, w * 0.241)
                    if h > 0.99:
                        rp.drape(a, -b - w * 0.426, z + h - 0.137, h * 0.579, 0.228)
                rp.ferns(a, -b - 0.44, z + 0.011, rand(0.31, 0.641))


def scatter(g):
    for x, y in [
        (8.144, 1.783),
        (8.239, 0.581),
        (8.688, 0.473),
        (11.246, 0.512),
        (11.221, 1.992),
        (8.143, 4.035),
        (11.44, 4.056),
        (9.614, 0.562),
    ]:
        with g.assembly("garden"):
            rp.moss(x, -y, 0.064, 0.245, 0.174, 0.111)
            rp.ferns(x, -y, 0.055, 0.482)
    for i in range(2031):
        x, y = rand(-5.61, 17.321), rand(-9.52, 13.377)
        u = 290 + 33.715 * (x - y)
        v = 117 + 16.857 * (x + y)
        if u < -30 or u > 830 or v < -32 or v > 478:
            continue
        if (-0.904 < x < 5.38 and -0.777 < y < 5.276) or (7.77 < x < 11.779 and -0.451 < y < 4.469):
            continue
        if bank(y, -1) - 0.22 < x < bank(y, 1) + 0.2 or (x < 0 and abs(y - 4.4) < 0.63):
            continue
        z = ground(x, y)
        with g.assembly("garden"):
            r = rng.random()
            if r < 0.128:
                w = rand(0.253, 0.637)
                foliage(x, -y, z + 0.083, w, 0.793 * w, 0.483 * w)
            elif r < 0.246:
                w = rand(0.089, 0.226)
                blob("mortar", x, -y, z, w, w * 0.92, w * 0.72, 0.099, 1)
            elif r < 0.557:
                tuft(x, y, z - 0.024, rand(0.22, 0.554))
            else:
                rp.ferns(x, -y, z - 0.016, rand(0.223, 0.7))
            if r < 0.054:
                m = pick(("ivory", "wax", "ruby", "red"))
                for j in range(6):
                    a, b = x + rand(-0.188, 0.221), y + rand(0.147, 0.422)
                    blob(m, a, -b, z + rand(0.149, 0.299), 0.059, 0.057, 0.046, level=1)


def landscape(g):
    banks(g)
    pool(g)
    shore(g)
    woodland(g)
    scatter(g)
    # Small irregular swathes on the sunny banks, away from the walkable tiles.
    for x, y in [
        (1.461, 6.263),
        (3.844, 7.713),
        (9.741, 5.249),
        (12.968, 2.318),
        (0.2, 5.901),
        (3.666, -1.101),
        (10.476, 7.31),
        (4.714, 5.652),
    ]:
        with g.assembly("wildflowers"):
            for j in range(5):
                a, b = x + rand(-0.298, 0.287), y + rand(-0.172, 0.194)
                z = ground(a, b)
                tuft(a, b, z - 0.012, 0.363)
                h = z + rand(0.149, 0.319)
                pipe("moss", [(a, -b, z), (a, -b, h)], 0.014)
                m = pick(("ivory", "ivory", "ruby"))
                for k in range(4):
                    blob(
                        m,
                        a + 0.048 * cos(k * pi / 2),
                        -b + 0.048 * sin(k * pi / 2),
                        h,
                        0.054,
                        0.054,
                        0.042,
                    )
                blob("wax", a, -b, h + 0.027, 0.04)
