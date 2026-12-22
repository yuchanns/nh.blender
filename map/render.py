"""Render the selected libnh sample with the approved native pixel renderer."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "arch"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(OUT)]
import render_fx as fx
import render_pixel as rp
import xian2_fx as anim
import xian2_pixel as px
from xian_pixel import lamp_response
from xian_sky import color, mix

from scenery import Mountain

X0, Y0, W, H = 59, 3, 19, 13
VIEW = (7.15, 6.59, 35.5)


def crop():
    data = json.loads((ROOT / "level1.json").read_text())
    assert data["seed"] == 2452
    cells = {
        (c["x"] - X0, c["y"] - Y0): c
        for c in data["cells"]
        if X0 <= c["x"] < X0 + W and Y0 <= c["y"] < Y0 + H
    }
    chunk = ["".join(cells[x, y]["ttychar"] for x in range(W)) for y in range(H)]
    assert chunk == [
        r[X0 : X0 + W] for r in (ROOT / "level1.txt").read_text().splitlines()[Y0 : Y0 + H]
    ]
    assert {c["room"] for c in cells.values() if c["terrain"].startswith("room")} == {5, 6, 7}
    assert not any(c.get("secret") for c in cells.values())
    (ROOT / "build/chunk.txt").write_text("\n".join(chunk) + "\n")
    return cells


def daylight(p, base, mat, lines, g):
    key = rp.unit(np.array([-0.755, -0.212, 1.13], np.float32))
    nl = np.maximum(0, rp.dot(p.n, key))
    sun = p.visibility(key, 5.82, p.live & (nl > 0))
    strength = (0.151 + 0.849 * sun) * nl
    ambient = [0.773, 0.782, 0.891] + strength[..., None] * [0.473, 0.43, 0.286]
    rgb = (base * ambient + [6, 6, 10]) * (0.681 + 0.319 * p.ao[..., None])
    rgb[p.is_kind("floor earth") & ~sun] *= [0.845, 0.898, 0.957]
    pane = p.is_mat("pane")
    rgb += rp.d.blur(pane[..., None] * np.array([255.0, 193.0, 87.0]), 5) * 0.185
    pit = p.is_kind("stairs_down cave")
    rgb[pit] = mix(rgb[pit], color("0d1126"), -1.99 * p.pos[pit, 2])
    rgb[p.is_kind("cave") & p.is_mat("black")] = color("101328")
    for pos in g.springs:
        rgb += lamp_response(p, base, pos, 0.661, 0.39, (0.106, 0.847, 1))
    flat = p.is_mat("pane spray foam fire hot ember") | p.plant
    rgb[flat] = base[flat]
    rgb[p.is_kind("cliffs")] *= [0.704, 0.776, 0.807]
    responses = {}
    for owner, (center, radius, power) in g.lights.items():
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
    return rp.byte(rgb), responses


def bake():
    geo = Mountain(crop())
    geo.build(VIEW)
    p = rp.Plate(geo)
    p.group = np.asarray(geo.groups)[p.part]
    p.warm = p.is_mat(
        "sand honey ochre wood nut oak lightwood leather clay pane wine red paper iron"
    )
    if not p.live.all() or not np.isfinite(p.depth).all() or np.ptp(p.ao) < 0.1:
        raise ValueError("Incomplete depth or AO")
    # Earth and inset flagstones share a surface. Suppress duplicate contours at their seams.
    trail = p.is_kind("trail")
    p.kind[trail] = "floor"
    lines = px.strokes(p)
    p.kind[trail] = "trail"
    outline = lines[0]
    print(
        "Outline, 2x2, isolated, top rims",
        outline.sum(),
        px.blocks(outline).sum(),
        px.isolated(outline).sum(),
        lines[2].sum(),
        flush=True,
    )
    assert not px.blocks(outline).any() and not px.isolated(outline).any()
    mat = fx.material_ids(p, lines)
    mat[p.is_kind("lightbox") & ~outline & ~lines[1]] = fx.FIRE
    assert not mat[outline | lines[1]].any()
    px.FOLIAGE["canopy"] = "113f44 18604c 529843"
    base = px.albedo(p, lines)
    for name, tones in [
        ("earth", ("af704b", "be8253", "d49960", "dda86e")),
        ("trail", ("986c4c", "af8057", "c49663", "cfa670")),
    ]:
        loc = p.is_kind(name)
        x, y = p.pos[loc, :2].T
        n = 0.64 * fx.noise(x * 2, y * 2, 29) + 0.36 * fx.noise(x * 11.1, y * 10.7, 29)
        base[loc] = np.array([color(c) for c in tones])[np.digitize(n, [0.31, 0.45, 0.66])]
    floor = p.is_kind("floor") & (p.n[..., 2] > 0.98)
    x, y = p.pos[..., 0], -p.pos[..., 1]
    stone = floor & (x > 11) & (y < 10)
    grain = fx.noise(x[stone] * 3.9, y[stone] * 4.3, 27)
    base[stone] = rp.byte(
        base[stone] * np.where(grain[:, None] > 0.71, [0.942, 0.957, 0.973], [1.0, 1.0, 1.0])
    )
    lit, lights = daylight(p, base, mat, lines, geo)
    print(
        "Floor pixels",
        p.is_kind("floor earth").sum(),
        "terrain occupancy",
        1 - np.isin(p.group, ["cliffs", "garden", "canopy", "pine", "maple"]).mean(),
        flush=True,
    )
    return px.Bake(p, lines, mat, px.ink(base, lines), lit, lights)


class Mist:
    """Advect two bands of fog over the far end of room 5, in screen pixels."""

    def __init__(self, b):
        p = b.plate
        x, y = p.project((2.47, -0.48, 0.12))
        u = p.cols - x
        v = p.rows - y
        # Taper towards the gateway; avoid tinting the door or its threshold.
        curl = fx.noise(u * 0.023, v * 0.043, 30) * 22 + fx.noise(u * 0.048, v * 0.097, 22) * 9 - 15
        edge = np.minimum((174 - np.abs(u)) * 0.55, 40 + 0.32 * u - v) + curl
        depth = np.clip((edge + 23) / 53, 0, 1)
        depth = depth * depth * (3 - 2 * depth)
        depth[p.is_kind("gate door roof")] = 0
        self.mask = (depth > 0.025) & (b.mat == 0) & ~b.lines[0] & ~b.lines[1]
        self.ink = (depth > 0) & (b.lines[0] | b.lines[1])
        self.wash = depth[self.ink] * 0.94
        self.u = u[self.mask].astype(float)
        self.v = v[self.mask].astype(float)
        self.depth = depth[self.mask]
        self.edge = edge[self.mask]
        self.tonal = fx.noise(self.u * 0.019, self.v * 0.058, 35)

    def haze(self, frame):
        frame[self.ink] = rp.byte(mix(frame[self.ink].astype(float), color("bad4d8"), self.wash))

    def draw(self, frame, t):
        self.haze(frame)
        u, v = self.u, self.v
        a = fx.noise(u * 0.018, v * 0.057, 28)

        # Phase blending preserves the field and its derivative at the join.
        def layer(scale, speed, offset):
            r = (t + offset) % 1
            k = r * r * (3 - 2 * r)
            x = u / scale + offset * 35
            y = v * 2.47 / scale + a * 0.45
            return (1 - k) * fx.noise(x - speed * r, y, 27) + k * fx.noise(
                x - speed * (r - 1), y, 27
            )

        puff = layer(40, 0.841, 0.047)
        strands = layer(21, 1.17, 0.584)
        band = np.clip(
            0.48 * puff
            + 0.22 * strands
            + 0.3 * self.tonal
            + 0.16 * np.cos(v * 0.213 + u * 0.048 + fx.TAU * t),
            0,
            1,
        )
        alpha = self.depth * np.clip(0.59 + 0.46 * band + (self.edge / 163), 0, 0.995)
        alpha = np.rint(alpha * 19) / 19
        cloud = np.array(
            [[130, 171, 185], [156, 196, 205], [184, 217, 219], [207, 231, 227], [225, 245, 238]]
        )
        fog = cloud[np.digitize(band, [0.26, 0.418, 0.595, 0.735])]
        frame[self.mask] = rp.byte(mix(frame[self.mask].astype(float), fog, alpha))


def main():
    b = bake()
    scene = anim.Animation(b)
    mist = Mist(b)
    mat = b.mat.copy()
    mat[mist.mask] = 4
    print("Tag counts", np.bincount(mat.ravel()), flush=True)
    frame = scene.frame(0)
    mist.draw(frame, 0)
    rp.d.png(ROOT / "build/first.png", frame)
    rp.d.png(ROOT / "build/mat.png", mat[..., None])
    if "--preview" not in sys.argv:
        from movies import clips

        clips(scene, mist, mat)


if __name__ == "__main__":
    main()
