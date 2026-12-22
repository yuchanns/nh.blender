"""One lighting sample per visible spray. Resolve indexed colors after the FX passes."""

import sys
from copy import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import render
import verify
from render import anim, color, fx, mix, px, rp
from render_v4 import cells
from render_v5 import KEY, contact, lamp, sky_cover
from vegetation_v5 import Grove, albedo
from vegetation_v6 import PALETTES, Plants
from verify_v4 import pixels

REVIEW = Path("/private/tmp/xian6_review")


class Neighbors:
    """Connect diagonal ink strokes, but require side contact within solid fills."""

    def __init__(self, mask, owners=None):
        y, x = np.where(mask)
        missing = len(y)
        points = np.full(np.array(mask.shape) + 2, missing, np.int32)
        points[y + 1, x + 1] = np.arange(missing)
        directions = px.NEIGHBORS if owners is None else rp.CARDINAL
        near = np.stack([points[y + 1 + dy, x + 1 + dx] for dy, dx in directions], axis=1)
        if owners is not None:
            near[np.append(owners, -1)[near] != owners[:, None]] = missing
        assert (near < missing).any(axis=1).all()
        self.near = near

    def isolated(self, tone):
        votes = np.append(tone, -1)[self.near]
        return ~(votes == tone[:, None]).any(axis=1)

    def clean(self, tone):
        # Simultaneous swaps between two singleton colors can oscillate.
        # Resolve them sequentially, keeping any newly formed pair intact.
        for i in np.flatnonzero(self.isolated(tone)):
            connected = self.near[i]
            adjacent = tone[connected[connected < len(tone)]]
            if tone[i] not in adjacent:
                tone[i] = np.bincount(adjacent).argmax()
        return tone


class Clumps:
    def __init__(self, plants):
        self.fill = plants.fill
        self.edge = plants.edge
        self.loc = y, x = np.where(self.fill)
        ids = plants.ids[self.loc]
        # Choose the closest surviving fragment, including when the anatomical
        # center of a spray is hidden behind another branch or a wall.
        cx, cy = np.array([d[2:4] for d in plants.domains])[ids].T
        order = np.argsort((x - cx) ** 2 + (y - cy) ** 2)
        active, first = np.unique(ids[order], return_index=True)
        self.index = np.searchsorted(active, ids)
        i = order[first]
        self.at = y[i], x[i]
        self.samples = np.zeros_like(self.fill)
        self.samples[self.at] = True
        self.names = plants.species[active]
        self.blades = np.array([d[0] == "bamboo" for d in plants.domains])[active]
        self.lip = plants.lip[self.loc].copy()
        edges, inverse = np.unique(plants.species[plants.ink_id], return_inverse=True)
        strokes = Neighbors(self.edge)
        strokes.clean(inverse)
        assert not strokes.isolated(inverse).any()
        self.ink = np.array([PALETTES[name][0] for name in edges])[inverse]
        self.ramps = np.array([PALETTES[name][[0, 1, 2, 3, -1]] for name in self.names])
        self.last = np.array([len(PALETTES[name]) - 1 for name in self.names])
        self.lamps = []
        self.neighbors = Neighbors(self.fill, ids)

    def daylight(self, p, nl, sun, canopy):
        at = self.at
        up = np.clip(0.5 + 0.5 * p.n[at][:, 2], 0, 1)
        core = np.clip(1 - 1.45 * p.inside[at] - 0.31 * (1 - up), 0.46, 1)
        wrap = np.clip(0.38 + 0.62 * nl[at], 0, 1)
        rim = np.clip(-nl[at] * 2.2, 0, 1) * p.fringe[at] * sun[at]
        diffuse = wrap * (0.13 + 0.87 * sun[at])
        self.light = (0.31 * up + 0.71 * diffuse + 0.1 * rim) * core
        self.light += 0.16 * p.ao[at] - 0.17 * canopy[at] - 0.07
        self.light += 0.025 * (self.names == "bamboo")
        self.light += 0.12 * np.isin(self.names, ["lily", "pink", "white", "red"])
        self.light -= 0.12 * np.isin(self.names, ["grass", "herb", "fern", "box"])
        self.light -= 0.15 * self.blades
        self.light -= 0.055 * np.isin(self.names, ["maple", "jade"])
        print("Light samples, visible foliage", len(up), len(self.index), flush=True)

    def bands(self, power=None):
        if power is None:
            main = np.full(len(self.names), 2)
        else:
            exposure = self.light + power[: len(self.lamps)] @ self.lamps
            main = np.digitize(exposure, [0.38, 0.78]) + 1
        main = np.minimum(main, self.last - 1)
        tone = np.minimum(main[self.index] + self.lip, self.last[self.index])
        tone[self.lip < 0] = 1
        return self.neighbors.clean(tone)

    def resolve(self, frame, power=None):
        tones = self.bands(power)
        frame[self.loc] = self.ramps[self.index, tones]
        frame[self.edge] = self.ink
        return tones


def fog_layer(p, base, mat, lines):
    # The existing R8 matte defines the mist in front of the distant room.
    # Recover its occlusion on the original geometry, before new ink can
    # change the projected boundary. The animated field is still procedural.
    old = pixels(render.OUT / "xian5_mat_1x.png", rp.W, rp.H, "gray")
    visible = np.frombuffer(old, np.uint8).reshape(mat.shape) == 4
    blank = np.zeros_like(visible)
    plate = px.Bake(p, (blank, blank), mat, base, base, {})
    field = render.Mist(plate).mask
    plate.lines = ((field & ~visible) | (~field & (lines[0] | lines[1])), blank)
    layer = render.Mist(plate)
    assert np.array_equal(layer.mask, visible)
    return layer


def daylight(p, base, mat, lines, geo):
    p.fog = fog_layer(p, base, mat, lines)
    plants = Plants(p, base, lines, mat)
    plants.populate(geo)
    clumps = p.clumps = Clumps(plants)
    assert np.isfinite(p.depth).all() and np.isfinite(p.pos).all()
    assert np.allclose(np.linalg.norm(p.n, axis=2), 1, atol=0.0001)
    # Keep the complete G-buffer and BVH. Only dispatch secondary rays at
    # clump centers and on ordinary surfaces, including all shadow receivers.
    p = copy(p)
    p.live = p.live & (~p.plant | clumps.samples)
    p.ao[:] = p.occlusion() * contact(p)
    nl = rp.dot(p.n, KEY)
    active = p.live & ((nl > 0) | p.plant)
    sun = p.visibility(KEY, 5.82, active)
    bare = copy(p)
    bare.tree = geo.shadow
    cast = bare.visibility(KEY, 5.82, active & ~sun) & ~sun
    pin = px.isolated(cast) & ~p.plant
    sun[pin] = True
    cast[pin] = False
    canopy = sky_cover(p, bare)
    clumps.daylight(p, nl, sun, canopy)
    shadow = cast & ~lines[0] & ~lines[1]
    hits = {
        k: int((shadow & p.is_kind(k)).sum())
        for k in ("cliffs", "floor", "trail", "wall", "roof", "plant")
    }
    print("Caster hits", hits, flush=True)
    assert all(hits.values())
    assert (sun & clumps.samples).any() and (clumps.samples & ~sun & ~cast).any()
    assert 0 <= p.ao.min() < p.ao.max() <= 1.0001

    # Match the v5 response on every non-foliage surface.
    strength = (0.151 + 0.849 * sun) * np.maximum(0, nl)
    ambient = [0.773, 0.782, 0.891] + strength[..., None] * [0.473, 0.43, 0.286]
    rgb = (base * ambient + [6, 6, 10]) * (0.681 + 0.319 * p.ao[..., None])
    rgb[p.is_kind("floor earth") & ~sun] *= [0.845, 0.898, 0.957]
    rgb[cast & ~p.plant & ~p.is_kind("floor earth")] *= [0.74, 0.826, 0.94]
    rgb *= 1 - canopy[..., None] * [0.38, 0.28, 0.15]
    pane = p.is_mat("pane")
    rgb += rp.d.blur(pane[..., None] * np.array([255.0, 193.0, 87.0]), 5) * 0.185
    pit = p.is_kind("stairs_down cave")
    rgb[pit] = mix(rgb[pit], color("0d1126"), -1.99 * p.pos[pit, 2])
    rgb[p.is_kind("cave") & p.is_mat("black")] = color("101328")
    for pos in geo.springs:
        flux = lamp(p, base, pos, 0.661, 0.39, (0.106, 0.847, 1))
        clumps.light += flux[clumps.at][:, 1] / 150
        rgb += flux
    flat = p.is_mat("pane spray foam fire hot ember")
    rgb[flat] = base[flat]
    rgb[p.is_kind("cliffs")] *= [0.704, 0.776, 0.807]
    responses = {}
    for owner, (center, radius, power) in geo.lights.items():
        u, v = p.project(center)
        r2 = (p.cols - u) ** 2 + (p.rows - v) ** 2
        response = lamp(p, base, center, radius, power, (1, 0.506, 0.152))
        flux = response[clumps.at][:, 0]
        clumps.lamps.append(np.where(flux > 1, flux / 54, 0))
        print("Lamp", owner, "clumps", (flux > 1).sum(), "peak", flux.max(), flush=True)
        response += np.exp(-r2[..., None] / (12.1 * radius) ** 2) * [53, 23, 4]
        valid = (r2 < 51**2) & ~p.plant & (mat == 0) & ~lines[0] & ~lines[1]
        loc = np.where(valid & (response.max(axis=2) > 0.68))
        responses[owner] = loc, response[loc]
        rgb[loc] += response[loc]
    rgb = np.minimum(rgb, 220) + 38 * (1 - np.exp(-np.maximum(0, rgb - 220) / 38))
    for loc, flux in responses.values():
        flux *= np.clip((258 - rgb[loc]) / 38, 0, 1)
    clumps.resolve(rgb, np.ones(len(responses)))
    return rp.byte(rgb), responses


class Scene(anim.Animation):
    def __init__(self, baked):
        super().__init__(baked)
        self.clumps = c = baked.plate.clumps
        self.mist = baked.plate.fog
        self.receiver[c.loc] = np.any(np.array(c.lamps) > 0, axis=0)[c.index]
        self.receiver[baked.lines[0]] = False
        self.static = (baked.mat == 0) & ~self.receiver
        self.base = baked.base.copy()
        self.mist.draw(self.base, 0)
        self.base_tones = c.resolve(self.base)

    def frame(self, index):
        rgb = super().frame(index)
        self.mist.draw(rgb, index / fx.N)
        self.tones = self.clumps.resolve(rgb, fx.flicker(index / fx.N))
        return rgb


def main():
    verify.check_level()
    with (
        patch.object(render, "crop", cells),
        patch.object(render, "Mountain", Grove),
        patch.object(px, "albedo", albedo),
        patch.object(render, "daylight", daylight),
    ):
        scene = Scene(render.bake())
    mat = scene.b.mat.copy()
    mat[scene.mist.mask] = 4
    assert not (scene.mist.mask & (scene.b.lines[0] | scene.b.lines[1])).any()
    print("Material counts", np.bincount(mat.ravel()), flush=True)
    if "--preview" in sys.argv:
        first = scene.frame(0)
        rp.d.png(REVIEW / "preview.png", first)
        rp.d.png(REVIEW / "base.png", scene.base)
        c = scene.clumps
        print("Fog over foliage", (scene.mist.mask & c.fill).sum())
        for name in PALETTES:
            print(name, np.bincount(scene.tones[c.names[c.index] == name], minlength=5))
        print(
            "Flicker variation",
            np.ptp(np.array([c.bands(fx.flicker(i / fx.N)) for i in range(fx.N)]), axis=0).sum(),
        )
    else:
        from verify_v6 import publish

        publish(scene, mat)


if __name__ == "__main__":
    main()
