"""Transport the original periodic FX fields into independent material samples."""

from types import SimpleNamespace

import numpy as np

import render
from atlas_v8 import HALF, PIXEL, RISE, N, coverage, encode
from render import fx, px, rp


def repair(frame):
    # Copy a whole sample, never interpolate four independent textures.
    mask = coverage(frame)
    frame[px.isolated(mask)] = np.zeros((), PIXEL)
    for _ in range(3):
        mask = coverage(frame)
        count = sum(np.roll(mask, d, (0, 1)).astype(np.int8) for d in rp.CARDINAL)
        holes = (~mask) & (count == 4)
        for axis in (0, 1):
            pair = (
                (~mask)
                & (count == 3)
                & np.roll(~mask, 1, axis)
                & (np.roll(count, 1, axis) == 3)
            )
            holes |= pair | np.roll(pair, -1, axis)
        if not holes.any():
            break
        for d in rp.CARDINAL:
            fill = holes & np.roll(mask, d, (0, 1))
            frame[fill] = np.roll(frame, d, (0, 1))[fill]
            holes[fill] = False


def water(p, frame, t):
    pool = np.where(p.material == "water")
    fall = np.where(np.isin(p.material, ["spray", "foam"]))
    y, x = p.rows[pool], p.cols[pool]
    u = y + x * 0.5
    w = fx.noise(u * 0.08 - 3 * t, y * 0.45, 3)
    wave = np.sin(y * 0.85 + fx.TAU * t - u * 0.06)
    ripple = fx.noise(y * 0.413 - 4 * t, x * 0.108 + np.sin(y * 0.133), 4)
    dist = np.hypot(x, 2 * (y + 9))
    crest = ((dist / 13 - 4 * t) % 1 < 0.132) | (ripple > 0.817)
    # Foam is material. Reflections and highlights belong to the runtime light pass.
    rgb = np.where(crest[:, None], [152, 234, 222], [44, 185, 192])
    n = p.n[pool] + np.stack((0.14 * wave, 0.24 * (w - 0.5), 0 * wave), axis=1)
    z = p.pos[pool][:, 2] + 0.003 * wave + 0.004 * (w - 0.5)
    frame[pool] = encode(
        rgb, rp.unit(n), z, np.where(crest[:, None], [35, 58, 52], [0, 18, 22])
    )
    y, x = p.rows[fall], p.cols[fall]
    z = p.pos[fall][:, 2]
    a = fx.noise(y * 0.11 - 10 * t, x * 0.8 + fx.hash12(x, 7.0) * 13, 10)
    b = fx.noise(y * 0.23 - 30 * t + 5, x * 0.5, 30)
    flow = fx.noise(-z * 2.961 - 7 * t, p.pos[fall][:, 0] * 19.3, 7)
    foam = ((p.material[fall] == "foam") | (z < 0.427)) & (flow > 0.32)
    streak = (a >= 0.58) | (b >= 0.8) | (flow > 0.661)
    rgb = np.array([[43, 183, 205], [105, 229, 230], [204, 251, 249]])[
        streak.astype(int) + foam
    ]
    n = rp.unit(p.n[fall] + np.stack((a - 0.5, b - 0.5, flow - 0.5), axis=1) * 0.27)
    frame[fall] = encode(
        rgb,
        n,
        z + 0.006 * (flow - 0.5),
        np.maximum(rgb - [98, 174, 179], 0) + [1, 17, 23],
    )


def paper(p, frame, t, index, gain):
    loc = np.where(p.kind == "lightbox")
    y, x = loc
    u = (x - x.mean()) / (np.ptp(x) * 0.54)
    v = (y - y.mean()) / (np.ptp(y) * 0.56)
    core = u**2 + 0.58 * (v - 0.111 * np.sin(fx.TAU * 3 * t + index)) ** 2
    band = np.digitize(core - 0.496 * (gain - 1), [0.213, 0.562])
    emission = np.array([[255, 183, 66], [255, 101, 36], [221, 48, 32]])[band] * (
        0.525 + 0.475 * gain
    )
    ribs = (y - y.min()) % 4 == 0
    emission[ribs] *= [0.974, 0.79, 0.81]
    frame["albedo"][loc[0], loc[1], :3] = np.where(
        ribs[:, None], [85, 17, 11], [114, 25, 16]
    )
    frame["emission"][loc] = rp.byte(emission * [0.88, 0.95, 0.9])


def flame(p, frame, t, owner, gain):
    loc = np.where(p.kind == "flame")
    y, x = loc
    h = np.ptp(y) + 1
    u = (y.max() - y) / h
    edge = np.zeros_like(u)
    for row in np.unique(y):
        at = y == row
        a, b = x[at].min(), x[at].max()
        edge[at] = abs(2 * x[at] - a - b) / (b - a + 1)
    rise = fx.noise(p.rows[loc] * 0.23 + 9 * t, p.cols[loc] * 0.34, 9)
    fine = fx.noise(p.rows[loc] * 0.42 + 15 * t, p.cols[loc] * 0.72, 15)
    heat = (
        1.26
        - 0.82 * u
        - 0.57 * edge
        + 0.69 * (rise - 0.5)
        + 0.3 * (fine - 0.5)
        + (gain - 1) * 0.85
    )
    angle = fx.TAU * t
    sway = np.sin(angle * 2 + owner * 2.4 + u * 2.1) + 0.52 * np.sin(
        angle * 5 - u * 3 + owner * 2.4
    )
    dst = x + np.rint(sway * u**1.55 * min(3.1, h * 0.14)).astype(int)
    keep = (heat > 0.12) | (u < 0.62)
    rgb = np.array([[224, 54, 14], [255, 145, 17], [255, 248, 154]])[
        np.digitize(heat, [0.43, 0.87])
    ]
    frame[loc] = np.zeros((), PIXEL)
    samples = encode([34, 9, 1], p.n[loc], p.pos[loc][:, 2], rgb * (0.58 + 0.42 * gain))
    frame[y[keep], dst[keep]] = samples[keep]
    repair(frame)


def animate(p, base, name, geo, props):
    index = {"paper_lamp_ew": 0, "paper_lamp_ns": 1, "candle": 2}.get(name)
    if name == "fountain":
        pos, radius, strength, tint = (0, 0, 0.21), 0.661, 0.39, [0.106, 0.847, 1]
        props["animation"] = ["water", "falling_water"]
    else:
        ((pos, radius, strength),) = geo.lights.values()
        tint = [1, 0.506, 0.152]
        props["animation"] = ["flame" if name == "candle" else "paper_glow"]
    gains = [
        float(fx.flicker(i / N)[index]) if index is not None else 1 for i in range(N)
    ]
    props["light"] = {
        "offset": [pos[0], -pos[1], pos[2]],
        "radius": radius,
        "strength": strength,
        "color": tint,
        "gains": gains,
    }
    frames = []
    for i in range(N + 1):
        frame = base.copy()
        t = i / N
        if name == "fountain":
            water(p, frame, t)
        elif name == "candle":
            flame(p, frame, t, index, gains[i % N])
        else:
            paper(p, frame, t, index, gains[i % N])
        frames.append(frame)
    assert np.array_equal(frames[0], frames.pop()), name
    return np.stack(frames)


def mist(lib):
    # Evaluate the v7 analytic fog over an empty local domain. Its origin
    # is the projected center of the cloud, independent of room and map.
    rows, cols = np.mgrid[-136:135, -199:200]
    blank = np.zeros(rows.shape, bool)
    field = SimpleNamespace(
        rows=rows, cols=cols, project=lambda _: (0, 0), is_kind=lambda _: blank
    )
    full = np.zeros((*rows.shape, 3), np.uint8)
    layer = render.Mist(px.Bake(field, (blank, blank), blank, full, full, {}))
    taper = np.clip((rows[layer.mask] + 132) / 90, 0, 1)
    layer.depth *= taper * taper * (3 - 2 * taper)
    frames = []
    y, x = np.where(layer.mask)
    bounds = []
    for i in range(N + 1):
        black = full.copy()
        white = np.full_like(full, 255)
        layer.draw(black, i / N)
        layer.draw(white, i / N)
        alpha = np.rint(
            (1 - (white[y, x, 0].astype(float) - black[y, x, 0]) / 255) * 19
        ).astype(int)
        red = black[y, x, 0] * 19.0 / np.maximum(1, alpha)
        palette = np.array(
            [
                [130, 171, 185],
                [156, 196, 205],
                [184, 217, 219],
                [205, 231, 227],
                [225, 245, 238],
            ]
        )
        tint = palette[np.abs(red[:, None] - palette[:, 0]).argmin(axis=1)].copy()
        frame = np.zeros(rows.shape, PIXEL)
        # Quantized density shares the unlit palette. Coverage stays binary.
        tint[:, 0] += alpha - 10
        tint[:, 1] += (alpha - 10) // 2
        altitude = np.full(rows.shape, 1.35)
        altitude[y, x] += alpha * 0.007
        dv, du = np.gradient(altitude)
        normals = rp.unit(
            np.stack(
                (-HALF * du - HALF / 2 * dv, HALF * du - HALF / 2 * dv, 1 + RISE * dv),
                axis=2,
            )
        )
        active = alpha > 0
        at = y[active], x[active]
        frame[at] = encode(tint[active], normals[at], altitude[at])
        repair(frame)
        frames.append(frame)
        a = cols[at] / (2 * HALF)
        b = (rows[at] + RISE * (altitude[at] - 1.35)) / HALF
        bounds.append([max(abs(b + a)), max(abs(b - a))])
    assert np.array_equal(frames[0], frames.pop())
    density = {int(r + a - 10): a / 19 for r in palette[:, 0] for a in range(1, 20)}
    assert len(density) == 95
    lib.add(
        "mist",
        [((199.5, 136.5 + 1.35 * RISE), np.stack(frames))],
        footprint=(2 * np.max(bounds, axis=0) + 0.1).round(3).tolist(),
        opacity_by_red=density,
        animation=["mist"],
        composite="Overlay after lighting excluding gates. Decode opacity_by_red[R]. No shadow or depth writes.",
    )
